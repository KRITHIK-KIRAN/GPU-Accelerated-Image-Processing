# GPU-Accelerated Image Processing Using CUDA

## 1. Project Overview

This project demonstrates how GPU acceleration can improve image processing performance using NVIDIA CUDA, Python, PyCUDA, and PyTorch.

Image processing operations are performed using both CPU-based and GPU-based implementations. The project explores parallel computing by executing image processing operations on an NVIDIA GPU.

The main objective is to understand GPU programming, CUDA kernel execution, parallel processing, and CPU-versus-GPU performance comparison.

## 2. Project Objectives

- Understand GPU computing and CUDA programming.
- Implement image processing operations using GPU acceleration.
- Compare CPU and GPU execution times.
- Develop custom CUDA kernels using PyCUDA.
- Use PyTorch CUDA operations for image processing.
- Analyze GPU performance using execution-time measurements.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NVIDIA CUDA | GPU parallel computing |
| PyCUDA | Executing custom CUDA kernels |
| PyTorch | GPU tensor operations |
| NumPy | Image and array processing |
| OpenCV | Image loading and processing |
| Matplotlib | Displaying images and performance graphs |
| Pandas | Storing performance measurements |
| Google Colab | Development and GPU execution environment |

## 4. Project Features

The project implements the following image processing operations:

### 4.1 RGB to Grayscale Conversion

Converts a color image into a grayscale image by combining the red, green, and blue color channels.

The standard grayscale conversion formula is:

```python
gray = 0.299 * R + 0.587 * G + 0.114 * B
```

The GPU implementation uses PyTorch CUDA tensor operations.

### 4.2 Gaussian Blur

Gaussian blur reduces image noise and smooths image details.

A Gaussian filter is applied to neighboring pixels to produce a blurred image.

A custom CUDA kernel is used through PyCUDA to perform the operation.

### 4.3 Image Sharpening

Image sharpening improves image details and makes edges more visible.

The operation uses neighboring pixel values to enhance image details.

A custom CUDA kernel is implemented using PyCUDA.

### 4.4 Sobel Edge Detection

Sobel edge detection identifies edges and boundaries in an image.

It uses horizontal and vertical gradient calculations to detect changes in image intensity.

The GPU implementation uses a custom CUDA kernel.

## 5. Project Structure

The project is organized into the following folders and files:

```text
GPU_Image_Processing/
│
├── README.md
├── requirements.txt
│
├── input/
│   └── original.png
│
├── output/
│   ├── grayscale.png
│   ├── gaussian_blur.png
│   ├── sharpened.png
│   └── sobel_edges.png
│
├── results/
│   ├── performance.csv
│   └── performance_comparison.png
│
├── screenshots/
│   └── execution_screenshot.png
│
└── GPU_Image_Processing.ipynb
```

*The notebook contains the project implementation. Folder and file names may differ slightly depending on the uploaded files.*

## 6. GPU Implementation

The project uses two approaches for GPU processing:

### PyTorch CUDA Operations

PyTorch provides GPU-enabled tensor operations that execute on CUDA-compatible NVIDIA GPUs.

Example of checking CUDA availability:

```python
import torch

if torch.cuda.is_available():
    print("CUDA is available")
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("CUDA is not available")
```

### PyCUDA Custom Kernels

PyCUDA allows Python programs to execute custom CUDA C kernels on an NVIDIA GPU.

Custom kernels are used for:

- Gaussian blur
- Image sharpening
- Sobel edge detection

The kernels process image pixels in parallel using CUDA threads and blocks.

## 7. CPU and GPU Performance Comparison

The project compares CPU and GPU execution times for image processing operations.

The performance measurements are saved in:

```text
results/performance.csv
```

A comparison graph is generated and saved as:

```text
results/performance_comparison.png
```

The comparison helps analyze:

- CPU execution time
- GPU execution time
- Differences in processing performance
- The effect of parallel computing

GPU performance can depend on image size, GPU hardware, memory transfers, kernel execution time, and initialization overhead.

Therefore, GPU acceleration does not necessarily provide faster execution for every image or operation.

## 8. Requirements

The main Python libraries used in this project are:

```text
numpy
pandas
matplotlib
opencv-python
torch
pycuda
```

The project also requires:

- Python 3
- An NVIDIA CUDA-compatible GPU
- Compatible NVIDIA GPU drivers and CUDA environment

## 9. Installation

Install the required Python libraries:

```bash
pip install numpy pandas matplotlib opencv-python torch pycuda
```

**Note:** PyCUDA requires a compatible CUDA development environment. Installation may need additional configuration depending on the operating system and CUDA version.

Google Colab can be used as the execution environment when a compatible GPU runtime is available.

## 10. Execution Instructions

### Step 1: Open Google Colab

Open the project notebook:

```text
GPU_Image_Processing.ipynb
```

### Step 2: Enable GPU Runtime

In Google Colab:

1. Open the Runtime menu.
2. Select Change runtime type.
3. Choose GPU as the hardware accelerator.
4. Save the changes.

### Step 3: Check GPU Availability

Run:

```python
!nvidia-smi
```

This displays information about the available NVIDIA GPU.

### Step 4: Execute the Notebook

Run the notebook cells in sequence.

The notebook performs the following tasks:

1. Imports the required libraries.
2. Loads the input image.
3. Checks GPU availability.
4. Performs RGB-to-grayscale conversion.
5. Applies Gaussian blur.
6. Performs image sharpening.
7. Detects edges using the Sobel operator.
8. Measures CPU and GPU execution times.
9. Saves processed images.
10. Generates performance comparison results.

### Step 5: View the Results

The processed images are saved in the output folder.

Performance measurements and graphs are saved in the results folder.

## 11. Output Results

The project generates the following processed images:

| Output File | Description |
|---|---|
| grayscale.png | Grayscale image |
| gaussian_blur.png | Gaussian blurred image |
| sharpened.png | Sharpened image |
| sobel_edges.png | Sobel edge detection result |

Performance results are stored in CSV format and visualized using a comparison graph.

## 12. Learning Outcomes

Through this project, the following concepts were explored:

- GPU computing and parallel processing.
- CUDA programming fundamentals.
- CUDA kernel execution.
- GPU memory operations.
- PyCUDA integration with Python.
- PyTorch GPU tensor operations.
- Image processing algorithms.
- CPU and GPU performance comparison.
- Performance measurement and visualization.

## 13. Challenges

Some of the challenges encountered during development included:

- Configuring the CUDA environment.
- Working with PyCUDA and NVIDIA GPU compatibility.
- Understanding CUDA thread and block execution.
- Managing image data between CPU and GPU memory.
- Measuring execution time accurately.
- Comparing CPU and GPU performance.

## 14. Conclusion

This project demonstrates the application of GPU acceleration to common image processing operations using CUDA.

By implementing grayscale conversion, Gaussian blur, image sharpening, and Sobel edge detection, the project provides practical experience with parallel computing.

The CPU-versus-GPU comparison helps demonstrate how GPU processing can be useful for computationally intensive image processing tasks.

The project also provides hands-on experience with Python, PyCUDA, PyTorch, CUDA kernels, and GPU performance analysis.

## 15. Project Files

- **Source Code:** Google Colab Jupyter Notebook (`.ipynb`)
- **Input Image:** `input/original.png`
- **Processed Images:** `output/`
- **Performance Data:** `results/performance.csv`
- **Performance Graph:** `results/performance_comparison.png`
- **Execution Evidence:** `screenshots/`

# GPU-Accelerated Image Processing Using CUDA

## 1. Import Required Libraries

```python
import cv2
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import pycuda.driver as cuda
import pycuda.autoinit
from pycuda.compiler import SourceModule
import time
import os
```

## 2. Check GPU Availability

```python
if torch.cuda.is_available():
    print("CUDA is available")
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("CUDA is not available")
```

## 3. Load Input Image

```python
image = cv2.imread("input/original.png")

if image is None:
    raise FileNotFoundError("Input image not found")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image)
plt.title("Original Image")
plt.axis("off")
plt.show()
```

## 4. RGB to Grayscale Conversion Using GPU

```python
def grayscale_gpu(image):
    image_tensor = torch.tensor(
        image, dtype=torch.float32, device="cuda"
    )

    gray = (
        0.299 * image_tensor[:, :, 0]
        + 0.587 * image_tensor[:, :, 1]
        + 0.114 * image_tensor[:, :, 2]
    )

    torch.cuda.synchronize()

    return gray.cpu().numpy().astype(np.uint8)
```

## 5. Gaussian Blur Using CUDA

```python
gaussian_kernel = """
__global__ void gaussian_blur(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float kernel[3][3] = {
            {1, 2, 1},
            {2, 4, 2},
            {1, 2, 1}
        };

        float sum = 0.0f;

        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int nx = min(max(x + dx, 0), width - 1);
                int ny = min(max(y + dy, 0), height - 1);

                sum += input[ny * width + nx] *
                       kernel[dy + 1][dx + 1];
            }
        }

        output[y * width + x] = (unsigned char)(sum / 16.0f);
    }
}
"""
```

## 6. Image Sharpening Using CUDA

```python
sharpen_kernel = """
__global__ void sharpen(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int center = input[y * width + x];

        int left = input[y * width + max(x - 1, 0)];
        int right = input[y * width + min(x + 1, width - 1)];

        int top = input[max(y - 1, 0) * width + x];
        int bottom = input[min(y + 1, height - 1) * width + x];

        int value = 5 * center - left - right - top - bottom;

        output[y * width + x] =
            (unsigned char)min(max(value, 0), 255);
    }
}
"""
```

## 7. Sobel Edge Detection Using CUDA

```python
sobel_kernel = """
__global__ void sobel(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {

        int gx = 0;
        int gy = 0;

        int sx[3][3] = {
            {-1, 0, 1},
            {-2, 0, 2},
            {-1, 0, 1}
        };

        int sy[3][3] = {
            {-1, -2, -1},
            { 0,  0,  0},
            { 1,  2,  1}
        };

        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {

                int nx = min(max(x + dx, 0), width - 1);
                int ny = min(max(y + dy, 0), height - 1);

                int pixel = input[ny * width + nx];

                gx += pixel * sx[dy + 1][dx + 1];
                gy += pixel * sy[dy + 1][dx + 1];
            }
        }

        int magnitude = (int)sqrtf(
            (float)(gx * gx + gy * gy)
        );

        output[y * width + x] =
            (unsigned char)min(magnitude, 255);
    }
}
"""
```

## 8. Compile CUDA Kernels

```python
gaussian_module = SourceModule(gaussian_kernel)
sharpen_module = SourceModule(sharpen_kernel)
sobel_module = SourceModule(sobel_kernel)

gaussian_func = gaussian_module.get_function("gaussian_blur")
sharpen_func = sharpen_module.get_function("sharpen")
sobel_func = sobel_module.get_function("sobel")
```

## 9. Execute CUDA Image Processing

```python
def run_cuda_kernel(function, image):
    height, width = image.shape

    input_gpu = cuda.mem_alloc(image.nbytes)
    output_gpu = cuda.mem_alloc(image.nbytes)

    cuda.memcpy_htod(input_gpu, image)

    block = (16, 16, 1)
    grid = (
        (width + 15) // 16,
        (height + 15) // 16,
        1
    )

    function(
        input_gpu,
        output_gpu,
        np.int32(width),
        np.int32(height),
        block=block,
        grid=grid
    )

    cuda.Context.synchronize()

    output = np.empty_like(image)
    cuda.memcpy_dtoh(output, output_gpu)

    input_gpu.free()
    output_gpu.free()

    return output
```

## 10. CPU Image Processing

```python
def grayscale_cpu(image):
    return cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

def gaussian_blur_cpu(image):
    return cv2.GaussianBlur(
        image, (3, 3), 0
    )

def sharpen_cpu(image):
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    return cv2.filter2D(
        image, -1, kernel
    )

def sobel_cpu(image):
    gx = cv2.Sobel(
        image, cv2.CV_64F, 1, 0, ksize=3
    )

    gy = cv2.Sobel(
        image, cv2.CV_64F, 0, 1, ksize=3
    )

    magnitude = np.sqrt(gx**2 + gy**2)

    return np.clip(
        magnitude, 0, 255
    ).astype(np.uint8)
```

## 11. Performance Measurement

```python
def benchmark(function, *args):
    start = time.perf_counter()

    result = function(*args)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    cuda.Context.synchronize()

    end = time.perf_counter()

    execution_time = end - start

    return result, execution_time
```

## 12. Save Performance Results

```python
results = []

operations = [
    ("Grayscale", grayscale_cpu, grayscale_gpu),
    ("Gaussian Blur", gaussian_blur_cpu, None),
    ("Sharpening", sharpen_cpu, None),
    ("Sobel Edge Detection", sobel_cpu, None)
]

for name, cpu_function, gpu_function in operations:
    cpu_result, cpu_time = benchmark(
        cpu_function, image
    )

    if gpu_function is not None:
        gpu_result, gpu_time = benchmark(
            gpu_function, image
        )

        results.append({
            "Operation": name,
            "CPU Time": cpu_time,
            "GPU Time": gpu_time
        })

performance_df = pd.DataFrame(results)

performance_df.to_csv(
    "results/performance.csv",
    index=False
)

print(performance_df)
```

## 13. Display Performance Comparison

```python
performance_df.plot(
    x="Operation",
    y=["CPU Time", "GPU Time"],
    kind="bar",
    figsize=(10, 6)
)

plt.title("CPU vs GPU Performance")
plt.ylabel("Execution Time (seconds)")
plt.xlabel("Image Processing Operation")
plt.tight_layout()

plt.savefig(
    "results/performance_comparison.png"
)

plt.show()
```

## 14. Save Processed Images

```python
os.makedirs("output", exist_ok=True)
os.makedirs("results", exist_ok=True)

gray = grayscale_gpu(image)

blurred = run_cuda_kernel(
    gaussian_func, gray
)

sharpened = run_cuda_kernel(
    sharpen_func, gray
)

edges = run_cuda_kernel(
    sobel_func, gray
)

cv2.imwrite("output/grayscale.png", gray)
cv2.imwrite("output/gaussian_blur.png", blurred)
cv2.imwrite("output/sharpened.png", sharpened)
cv2.imwrite("output/sobel_edges.png", edges)
```

## 15. Display Final Results

```python
images = [
    gray,
    blurred,
    sharpened,
    edges
]

titles = [
    "Grayscale",
    "Gaussian Blur",
    "Sharpened",
    "Sobel Edge Detection"
]

plt.figure(figsize=(12, 8))

for i in range(4):
    plt.subplot(2, 2, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()
```

# OUTPUT
<br>


### GrayScale
<br>
<img width="950" height="383" alt="image" src="https://github.com/user-attachments/assets/6605f4f0-98ec-452f-971c-9c68bfa312c2" />


<br>

### Gaussian blur
<br>
<img width="950" height="383" alt="image" src="https://github.com/user-attachments/assets/3508de73-60da-4680-b276-cd47d5b2dd25" />


<br<

### Sharpened
<br>
<img width="1182" height="318" alt="image" src="https://github.com/user-attachments/assets/9b65de0c-0add-4d2e-8be7-5be07b3bc98d" />

<br>

### Sobel Edge Detection
<br>
<img width="1182" height="318" alt="image" src="https://github.com/user-attachments/assets/27fe65ca-9019-42f7-9644-f7662afd1840" />


<br>

### CPU-GPU Performance Comparison
<br>
<img width="989" height="590" alt="image" src="https://github.com/user-attachments/assets/b635e532-3cd7-4de5-b089-a07232df68f8" />


<br>


## 16. Results

The project successfully demonstrates GPU-accelerated image processing using CUDA and Python.

The following operations were implemented:

- RGB to Grayscale Conversion
- Gaussian Blur
- Image Sharpening
- Sobel Edge Detection

The processed images were generated and saved successfully. CPU and GPU execution times were also measured and recorded in a CSV file.

The performance comparison graph provides a visual representation of the execution-time differences between CPU and GPU processing.

The results demonstrate the potential of GPU parallel processing for image processing applications. Actual performance depends on image dimensions, GPU hardware, memory transfer overhead, and kernel execution time.

## 17. Conclusion

The GPU-Accelerated Image Processing project provided practical experience in CUDA programming and parallel computing.

By implementing different image processing techniques using PyCUDA and PyTorch, the project demonstrated how GPU computing can be applied to computational tasks.

The project helped develop an understanding of CUDA kernels, GPU memory management, parallel execution, and CPU-versus-GPU performance analysis.

Overall, this project demonstrates the importance of GPU acceleration in image processing and provides a foundation for exploring more advanced parallel computing applications.

## 18. Future Enhancements

- Implement additional image processing algorithms.
- Optimize CUDA kernels for better performance.
- Test with larger image datasets.
- Explore shared memory and thread synchronization.
- Compare performance across different GPU architectures.
- Develop a simple graphical user interface for image processing.
