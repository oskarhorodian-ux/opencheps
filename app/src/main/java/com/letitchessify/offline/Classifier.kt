package com.letitchessify.offline

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONObject
import org.opencv.core.Mat
import java.nio.FloatBuffer
import kotlin.math.exp

/**
 * Direct Kotlin port of backend/detection/classifier.py.
 *
 * DualClassifier -> Classifier (holds both, lazy-loaded).
 * _SingleClassifier -> SingleClassifier.
 *
 * Model + label map assets expected at:
 *   assets/models/synthetic_classifier.onnx
 *   assets/models/synthetic_label_map.json   (optional -- falls back to
 *                                              DEFAULT_SYNTHETIC_LABEL_MAP)
 *   assets/models/physical_classifier.onnx
 *   assets/models/physical_label_map.json    (optional)
 */
class Classifier(private val context: Context) {

    companion object {
        val DEFAULT_SYNTHETIC_LABEL_MAP: Map<String, Int> = mapOf(
            "Empty" to 0,
            "wK" to 1, "wQ" to 2, "wR" to 3, "wB" to 4, "wN" to 5, "wP" to 6,
            "bK" to 7, "bQ" to 8, "bR" to 9, "bB" to 10, "bN" to 11, "bP" to 12
        )

        val DEFAULT_PHYSICAL_LABEL_MAP: Map<String, Int> = mapOf(
            "wK" to 0, "wQ" to 1, "wR" to 2, "wB" to 3, "wN" to 4, "wP" to 5,
            "bK" to 6, "bQ" to 7, "bR" to 8, "bB" to 9, "bN" to 10, "bP" to 11
        )
    }

    data class ClassResult(
        val label: String,
        val confidence: Float,
        val allProbs: Map<String, Float>
    )

    /** Direct port of _SingleClassifier. */
    inner class SingleClassifier(assetModelPath: String, assetLabelMapPath: String?, defaultLabelMap: Map<String, Int>) {
        private val ortEnv = OrtEnvironment.getEnvironment()
        private val session: OrtSession
        private val inputName: String
        private val idxToLabel: Map<Int, String>
        val numClasses: Int

        init {
            // FIXED: earlier versions of these assets used ONNX's external-
            // data format (a companion .onnx.data file) and were renamed
            // from their original export names (square_classifier.onnx ->
            // synthetic_classifier.onnx / physical_classifier.onnx). That
            // broke at runtime -- ONNX embeds the external-data filename
            // literally inside the .onnx file's own metadata at export
            // time, so renaming the files didn't update that internal
            // reference, and ONNX Runtime kept looking for a file literally
            // named "square_classifier.onnx.data" that no longer existed
            // under that name. Fixed by re-exporting both classifiers with
            // save_as_external_data=False (weights embedded directly in
            // the .onnx file) -- single self-contained file, loadable
            // straight from an in-memory byte array like the detector
            // models, no on-disk copy step needed anymore.
            val modelBytes = context.assets.open(assetModelPath).readBytes()
            session = ortEnv.createSession(modelBytes)
            inputName = session.inputNames.iterator().next()

            val labelMap = loadLabelMap(assetLabelMapPath, defaultLabelMap)
            idxToLabel = labelMap.entries.associate { (label, idx) -> idx to label }
            numClasses = labelMap.size
        }

        private fun loadLabelMap(assetPath: String?, default: Map<String, Int>): Map<String, Int> {
            if (assetPath == null) return default
            return try {
                val text = context.assets.open(assetPath).bufferedReader().readText()
                val json = JSONObject(text)
                val map = mutableMapOf<String, Int>()
                json.keys().forEach { k -> map[k] = json.getInt(k) }
                map
            } catch (e: Exception) {
                default
            }
        }

        /**
         * Matches _preprocess_for_model: [0,1] normalize -> (x-0.5)/0.5 -> [-1,1].
         * cropGray64 must already be a 64x64 CV_8UC1 Mat (grayscale, resized).
         */
        private fun preprocessForModel(cropGray64: Mat): FloatArray {
            val size = 64
            val out = FloatArray(size * size)
            val buf = ByteArray(size * size)
            cropGray64.get(0, 0, buf)
            for (i in 0 until size * size) {
                val v = (buf[i].toInt() and 0xFF) / 255.0f
                out[i] = (v - 0.5f) / 0.5f
            }
            return out // flattened (1,1,64,64) in row-major order
        }

        /**
         * Direct port of classify_batch(crops_dict).
         * cropsDict: square index -> 64x64 grayscale Mat.
         */
        fun classifyBatch(cropsDict: Map<Int, Mat>): Map<Int, ClassResult> {
            if (cropsDict.isEmpty()) return emptyMap()

            val squareIndices = cropsDict.keys.sorted()
            val batchSize = squareIndices.size
            val flat = FloatArray(batchSize * 64 * 64)
            for ((i, sqIdx) in squareIndices.withIndex()) {
                val pixels = preprocessForModel(cropsDict.getValue(sqIdx))
                System.arraycopy(pixels, 0, flat, i * 64 * 64, 64 * 64)
            }

            val shape = longArrayOf(batchSize.toLong(), 1, 64, 64)
            val inputTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(flat), shape)

            val results: Map<Int, ClassResult>
            inputTensor.use { tensor ->
                session.run(mapOf(inputName to tensor)).use { output ->
                    @Suppress("UNCHECKED_CAST")
                    val logits = output[0].value as Array<FloatArray> // (N, C)
                    val probsBatch = logits.map { softmax(it) }

                    val map = mutableMapOf<Int, ClassResult>()
                    for ((i, sqIdx) in squareIndices.withIndex()) {
                        val probs = probsBatch[i]
                        var bestIdx = 0
                        for (j in probs.indices) if (probs[j] > probs[bestIdx]) bestIdx = j
                        val allProbs = (0 until numClasses).associate { j ->
                            (idxToLabel[j] ?: "?") to probs[j]
                        }
                        map[sqIdx] = ClassResult(
                            label = idxToLabel[bestIdx] ?: "Empty",
                            confidence = probs[bestIdx],
                            allProbs = allProbs
                        )
                    }
                    results = map
                }
            }
            return results
        }

        private fun softmax(logits: FloatArray): FloatArray {
            val max = logits.max()
            val exps = logits.map { exp((it - max).toDouble()).toFloat() }
            val sum = exps.sum()
            return exps.map { it / sum }.toFloatArray()
        }
    }

    // Lazy-loaded, mirrors DualClassifier's @property lazy init
    private var _synthetic: SingleClassifier? = null
    private var _physical: SingleClassifier? = null

    val synthetic: SingleClassifier
        get() {
            if (_synthetic == null) {
                _synthetic = SingleClassifier(
                    "models/synthetic_classifier.onnx",
                    "models/synthetic_label_map.json",
                    DEFAULT_SYNTHETIC_LABEL_MAP
                )
            }
            return _synthetic!!
        }

    val physical: SingleClassifier
        get() {
            if (_physical == null) {
                _physical = SingleClassifier(
                    "models/physical_classifier.onnx",
                    "models/physical_label_map.json",
                    DEFAULT_PHYSICAL_LABEL_MAP
                )
            }
            return _physical!!
        }

    fun classifyBatch(cropsDict: Map<Int, Mat>, isPhysical: Boolean): Map<Int, ClassResult> {
        val clf = if (isPhysical) physical else synthetic
        return clf.classifyBatch(cropsDict)
    }

    fun isLoaded(isPhysical: Boolean): Boolean =
        if (isPhysical) _physical != null else _synthetic != null
}
