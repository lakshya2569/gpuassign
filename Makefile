CXX      = nvcc
CXXFLAGS = --std c++17 -I/usr/local/cuda/include -lcuda -Wno-deprecated-gpu-targets
OPENCV   = $(shell pkg-config --cflags --libs opencv4)

TARGET   = batchBlur.exe
SRC      = src/batchBlur.cu

.PHONY: all build clean run

all: clean build

build:
	$(CXX) $(CXXFLAGS) $(OPENCV) $(SRC) -o $(TARGET)

run:
	./$(TARGET) -i images -o output -l logs/run.log -t 256

clean:
	rm -f $(TARGET)
	rm -f output/*_blur.*
	rm -f logs/*.log