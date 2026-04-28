/*
 * CUDA Batch Image Linear Blur
 * Applies a 3-pixel horizontal linear blur to every image in a directory
 * using CUDA shared memory and constant memory.
 */
#include "batchBlur.hpp"

// ─────────────────────────────────────────────
// CUDA Kernel: 3-pixel horizontal linear blur
// Uses shared memory with halo cells for efficiency
// ─────────────────────────────────────────────
__global__ void applyLinearBlurKernel(uchar *r, uchar *g, uchar *b)
{
    // Shared memory layout: 3 channels, each block-wide + 2 halo cells
    extern __shared__ uchar sharedMem[];
    uchar *s_r = sharedMem;
    uchar *s_g = sharedMem + blockDim.x + 2;
    uchar *s_b = sharedMem + 2 * (blockDim.x + 2);

    int globalIdx = blockDim.x * blockIdx.x + threadIdx.x;
    int localIdx  = threadIdx.x + 1; // +1 offset for left halo
    int numPixels = d_rows * d_columns;

    if (globalIdx >= numPixels) return;

    // Load center pixels into shared memory
    s_r[localIdx] = r[globalIdx];
    s_g[localIdx] = g[globalIdx];
    s_b[localIdx] = b[globalIdx];

    // Load left halo (first thread in block)
    if (threadIdx.x == 0)
    {
        s_r[0] = (globalIdx > 0) ? r[globalIdx - 1] : r[globalIdx];
        s_g[0] = (globalIdx > 0) ? g[globalIdx - 1] : g[globalIdx];
        s_b[0] = (globalIdx > 0) ? b[globalIdx - 1] : b[globalIdx];
    }

    // Load right halo (last thread in block)
    if (threadIdx.x == blockDim.x - 1)
    {
        int ri = localIdx + 1;
        s_r[ri] = (globalIdx < numPixels - 1) ? r[globalIdx + 1] : r[globalIdx];
        s_g[ri] = (globalIdx < numPixels - 1) ? g[globalIdx + 1] : g[globalIdx];
        s_b[ri] = (globalIdx < numPixels - 1) ? b[globalIdx + 1] : b[globalIdx];
    }

    __syncthreads();

    // Determine column to avoid blurring across row boundaries
    int col = globalIdx % d_columns;

    uchar lr, lg, lb, rr, rg, rb;

    if (col == 0)
    {
        // Left edge: replicate self
        lr = s_r[localIdx]; lg = s_g[localIdx]; lb = s_b[localIdx];
    }
    else
    {
        lr = s_r[localIdx - 1]; lg = s_g[localIdx - 1]; lb = s_b[localIdx - 1];
    }

    if (col == d_columns - 1)
    {
        // Right edge: replicate self
        rr = s_r[localIdx]; rg = s_g[localIdx]; rb = s_b[localIdx];
    }
    else
    {
        rr = s_r[localIdx + 1]; rg = s_g[localIdx + 1]; rb = s_b[localIdx + 1];
    }

    // Write blurred result: average of left, center, right
    r[globalIdx] = (lr + s_r[localIdx] + rr) / 3;
    g[globalIdx] = (lg + s_g[localIdx] + rg) / 3;
    b[globalIdx] = (lb + s_b[localIdx] + rb) / 3;
}

// ─────────────────────────────────────────────
// Copy image dimensions to constant memory
// ─────────────────────────────────────────────
__host__ void copyDimensionsToDevice(int rows, int columns)
{
    cudaMemcpyToSymbol(d_rows,    &rows,    sizeof(int), 0, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(d_columns, &columns, sizeof(int), 0, cudaMemcpyHostToDevice);
}

// ─────────────────────────────────────────────
// Load image from disk into unified memory (R, G, B planes)
// ─────────────────────────────────────────────
__host__ std::tuple<int, int, uchar*, uchar*, uchar*> loadImageToDevice(const std::string &imagePath)
{
    Mat img = imread(imagePath, IMREAD_COLOR);
    if (img.empty())
    {
        cerr << "ERROR: Could not read image: " << imagePath << "\n";
        return {0, 0, nullptr, nullptr, nullptr};
    }

    int rows    = img.rows;
    int columns = img.cols;
    size_t size = sizeof(uchar) * rows * columns;

    uchar *r, *g, *b;
    cudaMallocManaged(&r, size);
    cudaMallocManaged(&g, size);
    cudaMallocManaged(&b, size);

    for (int y = 0; y < rows; ++y)
    {
        for (int x = 0; x < columns; ++x)
        {
            Vec3b rgb = img.at<Vec3b>(y, x);
            b[y * columns + x] = rgb.val[0];
            g[y * columns + x] = rgb.val[1];
            r[y * columns + x] = rgb.val[2];
        }
    }

    return {rows, columns, r, g, b};
}

// ─────────────────────────────────────────────
// Launch blur kernel on loaded image data
// ─────────────────────────────────────────────
__host__ void runBlurKernel(uchar *r, uchar *g, uchar *b, int rows, int columns, int threadsPerBlock)
{
    copyDimensionsToDevice(rows, columns);

    int totalPixels   = rows * columns;
    int blocksPerGrid = (totalPixels + threadsPerBlock - 1) / threadsPerBlock;
    int sharedMemSize = 3 * (threadsPerBlock + 2) * sizeof(uchar);

    applyLinearBlurKernel<<<blocksPerGrid, threadsPerBlock, sharedMemSize>>>(r, g, b);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        fprintf(stderr, "Kernel launch error: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    cudaDeviceSynchronize();
}

// ─────────────────────────────────────────────
// Save processed image to disk
// ─────────────────────────────────────────────
__host__ void saveImageFromDevice(uchar *r, uchar *g, uchar *b, int rows, int columns, const std::string &outputPath)
{
    Mat output(rows, columns, CV_8UC3);

    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < columns; ++x)
            output.at<Vec3b>(y, x) = Vec3b(b[y*columns+x], g[y*columns+x], r[y*columns+x]);

    vector<int> params = {IMWRITE_PNG_COMPRESSION, 6};
    imwrite(outputPath, output, params);
}

// ─────────────────────────────────────────────
// Free unified memory arrays
// ─────────────────────────────────────────────
__host__ void freeDeviceArrays(uchar *r, uchar *g, uchar *b)
{
    cudaFree(r);
    cudaFree(g);
    cudaFree(b);
}

// ─────────────────────────────────────────────
// Process every image in inputDir, write results to outputDir
// ─────────────────────────────────────────────
__host__ void processImageBatch(const std::string &inputDir,
                                 const std::string &outputDir,
                                 const std::string &logFile,
                                 int threadsPerBlock)
{
    fs::create_directories(outputDir);
    fs::create_directories(fs::path(logFile).parent_path());

    ofstream log(logFile, ios::app);
    if (!log.is_open())
    {
        cerr << "ERROR: Cannot open log file: " << logFile << "\n";
        exit(EXIT_FAILURE);
    }

    int imageCount   = 0;
    int successCount = 0;

    vector<string> extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"};

    cout << "Processing images in: " << inputDir << "\n";
    log  << "=== Batch Run ===\n";
    log  << "Input directory:  " << inputDir  << "\n";
    log  << "Output directory: " << outputDir << "\n";
    log  << "Threads per block: " << threadsPerBlock << "\n\n";

    for (const auto &entry : fs::directory_iterator(inputDir))
    {
        if (!entry.is_regular_file()) continue;

        string ext = entry.path().extension().string();
        // Convert extension to lowercase for matching
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

        bool validExt = false;
        for (const auto &e : extensions)
            if (ext == e) { validExt = true; break; }
        if (!validExt) continue;

        imageCount++;
        string inputPath  = entry.path().string();
        string filename   = entry.path().stem().string();
        string outputPath = outputDir + "/" + filename + "_blur" + ext;

        cout << "[" << imageCount << "] Processing: " << inputPath << "\n";
        log  << "Input:  " << inputPath  << "\n";

        try
        {
            auto [rows, columns, r, g, b] = loadImageToDevice(inputPath);

            if (r == nullptr)
            {
                log << "FAILED: Could not load image\n\n";
                continue;
            }

            cout << "  Dimensions: " << rows << " x " << columns
                 << " (" << rows * columns << " pixels)\n";
            log  << "  Dimensions: " << rows << " x " << columns << "\n";

            runBlurKernel(r, g, b, rows, columns, threadsPerBlock);

            saveImageFromDevice(r, g, b, rows, columns, outputPath);
            freeDeviceArrays(r, g, b);

            cout << "  Output:  " << outputPath << " [OK]\n";
            log  << "  Output: " << outputPath << " [OK]\n\n";
            successCount++;
        }
        catch (const Exception &e)
        {
            cerr << "  OpenCV exception: " << e.what() << "\n";
            log  << "  FAILED: " << e.what() << "\n\n";
        }
    }

    cout << "\n=== Done: " << successCount << "/" << imageCount << " images processed ===\n";
    log  << "=== Done: " << successCount << "/" << imageCount << " images processed ===\n";
    log.close();
}

// ─────────────────────────────────────────────
// Parse command-line arguments
// ─────────────────────────────────────────────
__host__ std::tuple<std::string, std::string, std::string, int> parseArgs(int argc, char *argv[])
{
    std::string inputDir       = "images";
    std::string outputDir      = "output";
    std::string logFile        = "logs/run.log";
    int         threadsPerBlock = 256;

    for (int i = 1; i < argc; i++)
    {
        std::string opt(argv[i]);
        if (i + 1 >= argc) break;
        std::string val(argv[++i]);

        if      (opt == "-i") inputDir        = val;
        else if (opt == "-o") outputDir       = val;
        else if (opt == "-l") logFile         = val;
        else if (opt == "-t") threadsPerBlock = atoi(val.c_str());
    }

    return {inputDir, outputDir, logFile, threadsPerBlock};
}

// ─────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────
int main(int argc, char *argv[])
{
    auto [inputDir, outputDir, logFile, threadsPerBlock] = parseArgs(argc, argv);

    cout << "=== CUDA Batch Image Linear Blur ===\n";
    cout << "Input dir:    " << inputDir        << "\n";
    cout << "Output dir:   " << outputDir       << "\n";
    cout << "Log file:     " << logFile         << "\n";
    cout << "Threads/block: " << threadsPerBlock << "\n\n";

    processImageBatch(inputDir, outputDir, logFile, threadsPerBlock);

    cudaError_t err = cudaDeviceReset();
    if (err != cudaSuccess)
    {
        fprintf(stderr, "cudaDeviceReset error: %s\n", cudaGetErrorString(err));
        return EXIT_FAILURE;
    }

    return 0;
}