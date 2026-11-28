#include "Request.h"
#include "Model.h"
#include "GPU.h"

// ==================== Request (Base Class) ====================

Request::Request(int id, const Model& model, int admissionCycle, std::string prompt)
    : id(id),
      model(model),
      admissionCycle(admissionCycle),
      tokens(model.tokenizer(prompt)),
      memoryBlocks(),
      reservedBlocks(0) {}

void Request::deallocateMemory(GPU& gpu) {
    for (std::size_t i = 0; i < memoryBlocks.size(); ++i) {
        gpu.release(memoryBlocks[i]);
    }
    memoryBlocks.clear();

    std::size_t toUnreserve = getNeedToUnreserve();
    if (toUnreserve > 0) {
        gpu.unreserve(toUnreserve, *this);
        reservedBlocks -= toUnreserve;
    }
}

int Request::getId() const {
    return id;
}

const Model& Request::getModel() const {
    return model;
}

int Request::getAdmissionCycle() const {
    return admissionCycle;
}

// ==================== GenerativeRequest ====================

GenerativeRequest::GenerativeRequest(int id, const Model& model, int admissionCycle, std::string prompt,
                                     std::string scriptedOutput, std::size_t maxOutputTokens)
    : Request(id, model, admissionCycle, prompt),
      scriptedOutput(scriptedOutput),
      maxOutputTokens(maxOutputTokens),
      outputTokens(model.tokenizer(scriptedOutput)),
      processedTokens(0) {
    if (outputTokens.size() > maxOutputTokens) {
        outputTokens.resize(maxOutputTokens);
    }
}

GenerativeRequest::GenerativeRequest(const GenerativeRequest& other, const Model& newModel)
    : Request(other.id, newModel, other.admissionCycle, ""),
      scriptedOutput(other.scriptedOutput),
      maxOutputTokens(other.maxOutputTokens),
      outputTokens(other.outputTokens),
      processedTokens(other.processedTokens) {
    tokens = other.tokens;
    memoryBlocks = other.memoryBlocks;
    reservedBlocks = other.reservedBlocks;
}

std::size_t GenerativeRequest::getNeededMemory(const GPU& gpu) const {
    PrefixMatch match = gpu.findLongestCachedPrefix(model.getId(), model.getEmbeddingSize(), tokens);
    std::size_t remainingTokens = (tokens.size() - match.matchedTokens) + maxOutputTokens;
    return remainingTokens * model.getEmbeddingSize();
}

std::size_t GenerativeRequest::getMaxNeededMemory() const {
    return (tokens.size() + maxOutputTokens) * model.getEmbeddingSize();
}

std::vector<std::string> GenerativeRequest::getCacheableTokens() const {
    return tokens;
}

void GenerativeRequest::allocateOneBlock(GPU& gpu, std::size_t slot) const {
    gpu.addMemoryBlock(*this, slot);
}

Request* GenerativeRequest::clone(const Model& newModel) const {
    return new GenerativeRequest(*this, newModel);
}

void GenerativeRequest::act(GPU& gpu) {
    if (finished()) {
        return;
    }

    std::size_t embSize = model.getEmbeddingSize();
    std::size_t blockSize = gpu.getBlockSize();
    std::size_t tokensPerBlock = blockSize / embSize;

    std::size_t blockIdx = processedTokens / tokensPerBlock;
    std::size_t tokenOffsetInBlock = processedTokens % tokensPerBlock;
    std::size_t intOffset = tokenOffsetInBlock * embSize;

    if (blockIdx >= memoryBlocks.size()) {
        std::size_t slot = gpu.allocateBlock(*this);
        gpu.acquire(slot);
        memoryBlocks.push_back(slot);
        if (reservedBlocks > 0) {
            --reservedBlocks;
        }
    }

    std::vector<std::string> contextTokens;
    contextTokens.reserve(processedTokens + 1);
    for (std::size_t i = 0; i <= processedTokens; ++i) {
        if (i < tokens.size()) {
            contextTokens.push_back(tokens[i]);
        } else {
            contextTokens.push_back(outputTokens[i - tokens.size()]);
        }
    }

    model.generateTokenEmbedding(contextTokens, gpu, memoryBlocks[blockIdx], intOffset);
    ++processedTokens;

    if (processedTokens % tokensPerBlock == 0) {
        gpu.assignPrefixToBlock(memoryBlocks[blockIdx], contextTokens, model.getId());
    }
}

bool GenerativeRequest::finished() const {
    return processedTokens >= tokens.size() + outputTokens.size();
}

void GenerativeRequest::reserveMemory(GPU& gpu) {
    PrefixMatch match = gpu.findLongestCachedPrefix(model.getId(), model.getEmbeddingSize(), tokens);
    std::size_t remainingTokens = (tokens.size() - match.matchedTokens) + maxOutputTokens;
    std::size_t blocksToReserve = gpu.getBlocksForMemory(remainingTokens * model.getEmbeddingSize());

    for (std::size_t i = 0; i < match.blockIds.size(); ++i) {
        gpu.acquire(match.blockIds[i]);
        memoryBlocks.push_back(match.blockIds[i]);
    }
    processedTokens = match.matchedTokens;

    if (blocksToReserve > 0) {
        gpu.reserve(blocksToReserve, *this);
    }
    reservedBlocks = blocksToReserve;
}

std::string GenerativeRequest::getOutput() const {
    std::string result;
    for (std::size_t i = 0; i < outputTokens.size(); ++i) {
        if (i > 0) {
            result += " ";
        }
        result += outputTokens[i];
    }
    return result;
}

std::size_t GenerativeRequest::getNeedToUnreserve() const {
    return reservedBlocks;
}

// ==================== EmbeddingRequest ====================

EmbeddingRequest::EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt)
    : Request(id, model, admissionCycle, prompt),
      currentTokenIndex(0),
      resultEmbedding(model.getEmbeddingSize(), 0) {}

EmbeddingRequest::EmbeddingRequest(const EmbeddingRequest& other, const Model& newModel)
    : Request(other.id, newModel, other.admissionCycle, ""),
      currentTokenIndex(other.currentTokenIndex),
      resultEmbedding(other.resultEmbedding) {
    tokens = other.tokens;
    memoryBlocks = other.memoryBlocks;
    reservedBlocks = other.reservedBlocks;
}

std::size_t EmbeddingRequest::getNeededMemory(const GPU& gpu) const {
    (void)gpu;
    return getMaxNeededMemory();
}

std::size_t EmbeddingRequest::getMaxNeededMemory() const {
    return 2 * model.getEmbeddingSize();
}

std::vector<std::string> EmbeddingRequest::getCacheableTokens() const {
    return {};
}

void EmbeddingRequest::allocateOneBlock(GPU& gpu, std::size_t slot) const {
    gpu.addMemoryBlock(*this, slot);
}

Request* EmbeddingRequest::clone(const Model& newModel) const {
    return new EmbeddingRequest(*this, newModel);
}

void EmbeddingRequest::act(GPU& gpu) {
    if (finished()) {
        return;
    }

    while (reservedBlocks > 0) {
        std::size_t slot = gpu.allocateBlock(*this);
        gpu.acquire(slot);
        memoryBlocks.push_back(slot);
        --reservedBlocks;
    }

    std::size_t embSize = model.getEmbeddingSize();
    std::size_t blockSize = gpu.getBlockSize();

    std::vector<std::string> singleToken(1, tokens[currentTokenIndex]);
    model.generateTokenEmbedding(singleToken, gpu, memoryBlocks[embSize / blockSize], embSize % blockSize);

    for (std::size_t d = 0; d < embSize; ++d) {
        std::size_t sumIdx = d;
        std::size_t tokIdx = embSize + d;
        int currentSum = gpu.readFromBlock(memoryBlocks[sumIdx / blockSize], sumIdx % blockSize);
        int tokVal = gpu.readFromBlock(memoryBlocks[tokIdx / blockSize], tokIdx % blockSize);
        gpu.writeToBlock(memoryBlocks[sumIdx / blockSize], sumIdx % blockSize, currentSum + tokVal);
    }

    ++currentTokenIndex;

    if (finished()) {
        int count = static_cast<int>(tokens.size());
        for (std::size_t d = 0; d < embSize; ++d) {
            int sumVal = gpu.readFromBlock(memoryBlocks[d / blockSize], d % blockSize);
            resultEmbedding[d] = sumVal / count;
        }
    }
}

bool EmbeddingRequest::finished() const {
    return currentTokenIndex >= tokens.size();
}

void EmbeddingRequest::reserveMemory(GPU& gpu) {
    std::size_t blocks = gpu.getBlocksForMemory(getMaxNeededMemory());
    if (blocks > 0) {
        gpu.reserve(blocks, *this);
    }
    reservedBlocks = blocks;
}

std::string EmbeddingRequest::getOutput() const {
    std::string result = "[";
    for (std::size_t i = 0; i < resultEmbedding.size(); ++i) {
        if (i > 0) {
            result += ", ";
        }
        result += std::to_string(resultEmbedding[i]);
    }
    result += "]";
    return result;
}

std::size_t EmbeddingRequest::getNeedToUnreserve() const {
    return 0;
}