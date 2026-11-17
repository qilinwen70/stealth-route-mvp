CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
BUILD_DIR := build
TARGET := $(BUILD_DIR)/stealth_route_mvp

.PHONY: all run clean

all: $(TARGET)

$(TARGET): src/main.cpp
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/main.cpp -o $(TARGET)

run: all
	$(TARGET)

clean:
	rm -rf $(BUILD_DIR)
