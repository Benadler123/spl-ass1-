#include "GPU.h"
#include "MemoryBlock.h"
#include "Request.h"
#include <stdexcept>

GPU::GPU(std::size_t blocksNum, std::size_t blockSize)
    : blocksNum(blocksNum),
      blockSize(blockSize),
      memory(blocksNum, nullptr),
      reservedSlots(0),
      prefixCache(),
      evictions(0) {}

std::size_t GPU::getBlocksForMemory(std::size_t requiredMemory) const {
    if (blockSize == 0) {
        throw std::invalid_argument("Block size cannot be zero");
    }
    return (requiredMemory / blockSize) + (requiredMemory % blockSize != 0 ? 1 : 0);
}

std::size_t GPU::getBlocksNum() const {
    return blocksNum;
}

std::size_t GPU::getBlockSize() const {
    return blockSize;
}

std::size_t GPU::availableSlots() const {
    std::size_t freeOrEvictable = 0;
    for (std::size_t i = 0; i < memory.size(); ++i) {
        if (memory[i] == nullptr || memory[i]->getRefCount() == 0) {
            ++freeOrEvictable;
        }
    }
    if (freeOrEvictable <= reservedSlots) {
        return 0;
    }
    return freeOrEvictable - reservedSlots;
}

void GPU::reserve(std::size_t n, const Request& request) {
    (void)request;
    if (n > availableSlots()) {
        throw std::runtime_error("Not enough available slots to reserve");
    }
    reservedSlots += n;
}

void GPU::unreserve(std::size_t n, const Request& request) {
    (void)request;
    if (n >= reservedSlots) {
        reservedSlots = 0;
    } else {
        reservedSlots -= n;
    }
}

int GPU::readFromBlock(std::size_t blockId, std::size_t offset) const {
    if (blockId >= memory.size() || memory[blockId] == nullptr) {
        throw std::out_of_range("Invalid or empty block slot");
    }
    return memory[blockId]->readFromBlock(offset);
}

void GPU::writeToBlock(std::size_t blockId, std::size_t offset, int value) {
    if (blockId >= memory.size() || memory[blockId] == nullptr) {
        throw std::out_of_range("Invalid or empty block slot");
    }
    memory[blockId]->writeToBlock(offset, value);
}

void GPU::acquire(std::size_t slot) {
    if (slot >= memory.size() || memory[slot] == nullptr) {
        throw std::out_of_range("Invalid or empty block slot");
    }
    memory[slot]->acquire();
}

void GPU::release(std::size_t slot) {
    if (slot >= memory.size() || memory[slot] == nullptr) {
        throw std::out_of_range("Invalid or empty block slot");
    }
    IdleAction action = memory[slot]->release();
    if (memory[slot]->getRefCount() == 0) {
        if (action == IdleAction::Destroy || !hasPrefixEntryForSlot(slot)) {
            removePrefixEntriesForSlot(slot);
            delete memory[slot];
            memory[slot] = nullptr;
        }
    }
}

bool GPU::hasPrefixEntryForSlot(std::size_t slot) const {
    for (const auto& entry : prefixCache) {
        if (entry.second == slot) {
            return true;
        }
    }
    return false;
}

void GPU::removePrefixEntriesForSlot(std::size_t slot) {
    for (auto it = prefixCache.begin(); it != prefixCache.end(); ) {
        if (it->second == slot) {
            it = prefixCache.erase(it);
        } else {
            ++it;
        }
    }
}

std::size_t GPU::allocateBlock(const Request& request) {
    std::size_t chosenSlot = memory.size();

    for (std::size_t i = 0; i < memory.size(); ++i) {
        if (memory[i] == nullptr) {
            chosenSlot = i;
            break;
        }
    }

    if (chosenSlot == memory.size()) {
        for (std::size_t i = 0; i < memory.size(); ++i) {
            if (memory[i]->getRefCount() == 0) {
                removePrefixEntriesForSlot(i);
                delete memory[i];
                memory[i] = nullptr;
                ++evictions;
                chosenSlot = i;
                break;
            }
        }
    }

    if (chosenSlot == memory.size()) {
        throw std::runtime_error("No available memory blocks on GPU");
    }
    request.allocateOneBlock(*this, chosenSlot);
    if (reservedSlots > 0) {
        --reservedSlots;
    }
    return chosenSlot;
}

void GPU::addMemoryBlock(const GenerativeRequest& request, std::size_t slot) {
    (void)request;
    if (slot >= memory.size() || memory[slot] != nullptr) {
        throw std::out_of_range("Invalid or occupied slot");
    }
    memory[slot] = new KVBlock(blockSize);
}

void GPU::addMemoryBlock(const EmbeddingRequest& request, std::size_t slot) {
    (void)request;
    if (slot >= memory.size() || memory[slot] != nullptr) {
        throw std::out_of_range("Invalid or occupied slot");
    }
    memory[slot] = new EmbeddingWorkspace(blockSize);
}

void GPU::assignPrefixToBlock(std::size_t block, const std::vector<std::string>& prefixTokens, const std::string& modelId) {
    if (block >= memory.size() || memory[block] == nullptr) {
        throw std::out_of_range("Invalid or empty block slot");
    }
    auto key = std::make_pair(modelId, prefixTokens);
    if (prefixCache.find(key) == prefixCache.end()) {
        removePrefixEntriesForSlot(block);
        prefixCache[key] = block;
    }
}

PrefixMatch GPU::findLongestCachedPrefix(const std::string& modelId, std::size_t embeddingSize,
                                        const std::vector<std::string>& promptTokens) const {
    PrefixMatch result{0, {}};
    if (embeddingSize == 0 || blockSize < embeddingSize) {
        return result;
    }

    std::size_t tokensPerBlock = blockSize / embeddingSize;
    for (std::size_t end = tokensPerBlock; end <= promptTokens.size(); end += tokensPerBlock) {
        std::vector<std::string> currentPrefix(promptTokens.begin(), promptTokens.begin() + end);
        auto it = prefixCache.find(std::make_pair(modelId, currentPrefix));
        if (it != prefixCache.end() && it->second < memory.size() && memory[it->second] != nullptr) {
            result.matchedTokens = end;
            result.blockIds.push_back(it->second);
        } else {
            break;
        }
    }
    return result;
}

void GPU::copyMemoryFromOtherGPU(const GPU& other, const std::vector<std::size_t>& blocks) {
    if (this == &other) {
        return;
    }
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        std::size_t srcSlot = blocks[i];
        if (srcSlot >= other.memory.size() || other.memory[srcSlot] == nullptr) {
            throw std::out_of_range("Invalid block slot for GPU copy");
        }

        std::vector<std::pair<std::string, std::vector<std::string>>> keysForSlot;
        for (const auto& entry : other.prefixCache) {
            if (entry.second == srcSlot) {
                keysForSlot.push_back(entry.first);
            }
        }

        bool allAlreadyCached = !keysForSlot.empty();
        for (std::size_t k = 0; k < keysForSlot.size(); ++k) {
            auto it = prefixCache.find(keysForSlot[k]);
            if (it == prefixCache.end() || it->second >= memory.size() || memory[it->second] == nullptr) {
                allAlreadyCached = false;
                break;
            }
        }
        if (allAlreadyCached) {
            continue;
        }

        std::size_t dstSlot = memory.size();
        for (std::size_t d = 0; d < memory.size(); ++d) {
            if (memory[d] == nullptr) {
                dstSlot = d;
                break;
            }
        }
        if (dstSlot == memory.size()) {
            for (std::size_t d = 0; d < memory.size(); ++d) {
                if (memory[d]->getRefCount() == 0) {
                    removePrefixEntriesForSlot(d);
                    delete memory[d];
                    memory[d] = nullptr;
                    ++evictions;
                    dstSlot = d;
                    break;
                }
            }
        }
        if (dstSlot == memory.size()) {
            throw std::runtime_error("No available memory blocks on destination GPU");
        }

        memory[dstSlot] = other.memory[srcSlot]->clone();
        while (memory[dstSlot]->getRefCount() > 0) {
            memory[dstSlot]->release();
        }
        for (std::size_t k = 0; k < keysForSlot.size(); ++k) {
            prefixCache[keysForSlot[k]] = dstSlot;
        }
    }
}

GPU::~GPU() {
    for (std::size_t i = 0; i < memory.size(); ++i) {
        delete memory[i];
    }
}

GPU::GPU(const GPU& other)
    : blocksNum(other.blocksNum),
      blockSize(other.blockSize),
      memory(other.memory.size(), nullptr),
      reservedSlots(other.reservedSlots),
      prefixCache(other.prefixCache),
      evictions(other.evictions) {
    for (std::size_t i = 0; i < other.memory.size(); ++i) {
        if (other.memory[i] != nullptr) {
            memory[i] = other.memory[i]->clone();
        }
    }
}

GPU& GPU::operator=(const GPU& other) {
    if (this == &other) {
        return *this;
    }
    std::vector<MemoryBlock*> newMemory(other.memory.size(), nullptr);
    for (std::size_t i = 0; i < other.memory.size(); ++i) {
        if (other.memory[i] != nullptr) {
            newMemory[i] = other.memory[i]->clone();
        }
    }
    for (std::size_t i = 0; i < memory.size(); ++i) {
        delete memory[i];
    }
    blocksNum = other.blocksNum;
    blockSize = other.blockSize;
    memory = std::move(newMemory);
    reservedSlots = other.reservedSlots;
    prefixCache = other.prefixCache;
    evictions = other.evictions;
    return *this;
}

GPU::GPU(GPU&& other) noexcept
    : blocksNum(other.blocksNum),
      blockSize(other.blockSize),
      memory(std::move(other.memory)),
      reservedSlots(other.reservedSlots),
      prefixCache(std::move(other.prefixCache)),
      evictions(other.evictions) {
    other.blocksNum = 0;
    other.blockSize = 0;
    other.reservedSlots = 0;
    other.evictions = 0;
}

GPU& GPU::operator=(GPU&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    for (std::size_t i = 0; i < memory.size(); ++i) {
        delete memory[i];
    }
    blocksNum = other.blocksNum;
    blockSize = other.blockSize;
    memory = std::move(other.memory);
    reservedSlots = other.reservedSlots;
    prefixCache = std::move(other.prefixCache);
    evictions = other.evictions;

    other.blocksNum = 0;
    other.blockSize = 0;
    other.reservedSlots = 0;
    other.evictions = 0;
    return *this;
}

bool GPU::isBlockIdle(std::size_t slot) const {
    if (slot >= memory.size() || memory[slot] == nullptr) {
        return false;
    }
    return memory[slot]->getRefCount() == 0;
}

std::size_t GPU::getEvictions() const {
    return evictions;
}