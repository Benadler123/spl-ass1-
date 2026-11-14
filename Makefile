CXX = g++
CXXFLAGS = -Wall -Weffc++ -std=c++11 -g -Iinclude

SRCS = $(wildcard src/*.cpp)
OBJS = $(patsubst src/%.cpp, bin/%.o, $(SRCS))
TARGET = bin/server

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) -o $@ $^

bin/%.o: src/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

.PHONY: clean all

clean:
	rm -f bin/*.o $(TARGET)