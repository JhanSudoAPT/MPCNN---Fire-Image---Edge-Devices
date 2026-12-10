File Description and Execution Workflow
1. mpcnn.py: Trains and evaluates the MPCNN model for Fire/No-Fire classification. It includes data augmentation, comparison of Grid configurations, performance metrics, and conversion to TensorFlow Lite.

2. MPCNN_INT8_Diagnostic.py: Performs INT8 Post-Training Quantization (PTQ), analyzes errors relative to the FP32 model, and exports the quantized weights and parameters to MPCNN_weights.h.

3. Test.ino: Implements INT8 MPCNN inference on the ESP32 and evaluates execution time, RAM, PSRAM, and Flash memory usage.

Execution Workflow: First, run the training process. Next, perform the INT8 quantization, diagnostic analysis, and export. Finally, upload the implementation to the ESP32 to conduct performance tests.


