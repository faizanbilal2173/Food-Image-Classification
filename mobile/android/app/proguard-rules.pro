# ONNX Runtime's native library looks up its Java classes and methods by name through JNI
# (e.g. ai.onnxruntime.TensorInfo). R8 must not rename or remove them, or OrtSession.run
# aborts with "JNI DETECTED ERROR: java_class == null" in release builds.
-keep class ai.onnxruntime.** { *; }
-keepclassmembers class ai.onnxruntime.** { *; }
