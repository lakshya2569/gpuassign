#ifndef BATCHBLUR_HPP
#define BATCHBLUR_HPP

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <tuple>
#include <filesystem>
#include <stdio.h>
#include <cuda_runtime.h>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

// Constant memory for image dimensions
__device__ __constant__ int d_rows;
__device__ __constant__ int d_columns;

// Kernel declaration
__global__ void applyLinearBlurKernel(uchar *r, uchar *g, uchar *b);

// Host function declarations
__host__ void copyDimensionsToDevice(int rows, int columns);
__host__ std::tuple<int, int, uchar*, uchar*, uchar*> loadImageToDevice(const std::string &imagePath);
__host__ void runBlurKernel(uchar *r, uchar *g, uchar *b, int rows, int columns, int threadsPerBlock);
__host__ void saveImageFromDevice(uchar *r, uchar *g, uchar *b, int rows, int columns, const std::string &outputPath);
__host__ void freeDeviceArrays(uchar *r, uchar *g, uchar *b);
__host__ void processImageBatch(const std::string &inputDir, const std::string &outputDir, const std::string &logFile, int threadsPerBlock);
__host__ std::tuple<std::string, std::string, std::string, int> parseArgs(int argc, char *argv[]);

#endif // BATCHBLUR_HPP