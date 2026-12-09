
# GPU-Accelerated Image Processing Using CUDA

## Project Overview

This project demonstrates GPU-accelerated image processing
using NVIDIA CUDA.

The application implements four image-processing operations:

1. RGB to Grayscale Conversion
2. Gaussian Blur
3. Image Sharpening
4. Sobel Edge Detection

## Technologies Used

- Python
- NVIDIA CUDA
- PyCUDA
- PyTorch
- OpenCV
- NumPy
- Matplotlib

## GPU Implementation

Custom CUDA kernels are implemented using PyCUDA
for Gaussian Blur, Image Sharpening, and Sobel Edge Detection.

PyTorch CUDA operations are used for grayscale conversion.

Each CUDA thread processes an individual image pixel,
allowing parallel image processing.

## CPU vs GPU Performance

The project compares CPU and GPU execution times
for the implemented image-processing operations.

Performance results are available in:

results/performance.csv

The comparison chart is available in:

results/performance_comparison.png

## Project Structure

GPU_Image_Processing/
    input/
    output/
    results/
    screenshots/
    README.md
    requirements.txt

## Installation

Install the required libraries:

pip install numpy opencv-python matplotlib pandas
pip install torch pycuda

Note: PyCUDA requires a compatible NVIDIA CUDA development
environment. Google Colab GPU runtime can be used for execution.

## Execution

Open the Google Colab notebook and execute the cells
in their listed order.

Enable an NVIDIA GPU runtime before execution.

## Expected Outputs

- Grayscale image
- Gaussian blurred image
- Sharpened image
- Sobel edge detection image
- CPU vs GPU performance comparison

## Conclusion

This project demonstrates how GPU parallel computing
can accelerate computationally intensive image-processing
operations using CUDA.
