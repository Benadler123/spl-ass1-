#include "MemoryBlock.h"
#include <stdexcept>

MemoryBlock::MemoryBlock(size_t size)
    : size(size), refCount(0), data(new int[size]()) {}

int MemoryBlock::readFromBlock(std::size_t offset) const {
    if (offset >= size) {
        throw std::out_of_range("Offset out of bounds");
    }
    return data[offset];
}

void MemoryBlock::writeToBlock(std::size_t offset, int value) {
    if (offset >= size) {
        throw std::out_of_range("Offset out of bounds");
    }
    data[offset] = value;
}

void MemoryBlock::acquire() {
    ++refCount;
}
int MemoryBlock::getRefCount() const {
    return refCount;
}

IdleAction MemoryBlock::release() {
    if (refCount > 0) {
        --refCount;
    }
    if (refCount == 0) {
        return onLastRelease();
    }
    return IdleAction::KeepCached;
}   
MemoryBlock::~MemoryBlock() {
    delete[] data;
}

MemoryBlock::MemoryBlock(const MemoryBlock& other)
    : size(other.size), refCount(other.refCount), data(new int[other.size]) {
    for (size_t i = 0; i < size; ++i) {
        data[i] = other.data[i];
    }
}

MemoryBlock& MemoryBlock::operator=(const MemoryBlock& other) {
    if (this == &other) {
        return *this;
    }
    int* newData = new int[other.size];
    for (size_t i = 0; i < other.size; ++i) {
        newData[i] = other.data[i];
    }
    delete[] data;
    size = other.size;
    refCount = other.refCount;
    data = newData;
    return *this;
}

MemoryBlock::MemoryBlock(MemoryBlock&& other) noexcept
    : size(other.size), refCount(other.refCount), data(other.data) {
    other.size = 0;
    other.refCount = 0;
    other.data = nullptr;
}

MemoryBlock& MemoryBlock::operator=(MemoryBlock&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    delete[] data;
    size = other.size;
    refCount = other.refCount;
    data = other.data;

    other.size = 0;
    other.refCount = 0;
    other.data = nullptr;
    return *this;
}
KVBlock::KVBlock(size_t size)
    : MemoryBlock(size) {}

IdleAction KVBlock::onLastRelease() const {
    return IdleAction::KeepCached;
}

MemoryBlock* KVBlock::clone() const {
    return new KVBlock(*this);
}

EmbeddingWorkspace::EmbeddingWorkspace(size_t size)
    : MemoryBlock(size) {}

IdleAction EmbeddingWorkspace::onLastRelease() const {
    return IdleAction::Destroy;
}

MemoryBlock* EmbeddingWorkspace::clone() const {
    return new EmbeddingWorkspace(*this);
}