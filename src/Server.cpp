#include <fstream>
#include <iostream>
#include <stdexcept>
#include "json.hpp"

#include "Server.h"
#include "Model.h"
#include "SchedulingPolicy.h"

using namespace std;
using json = nlohmann::json;

Config Server::readConfig(string configPath) const{
    std::ifstream input(configPath);
    json config;
    input >> config;
    // All the GPUs have the same block size.
    size_t blockSize = config["block_size"].get<size_t>();
    vector<GPUConfig> gpuConfigs;
    for(auto& gpu: config["gpus"]){
        size_t memoryBytes = gpu["memory_bytes"].get<size_t>();
        GPUConfig gpuConfig{memoryBytes};
        gpuConfigs.push_back(gpuConfig);
    }
    vector<ModelConfig> modelConfigs;
    for(auto& model: config["models"]){
        string id = model["id"].get<string>();
        size_t embeddingSize = model["embedding_size"].get<size_t>();
        ModelConfig modelConfig{id, embeddingSize};
        modelConfigs.push_back(modelConfig);
    }
    vector<RequestConfig> requestConfigs;
    for(auto& request: config["requests"]){
        size_t id = request["id"].get<size_t>();
        string typeStr = request["type"].get<string>();
        if(typeStr != "generative" && typeStr != "text_embedder"){
            throw invalid_argument("invalid request type");
        }
        RequestType type = typeStr=="generative"?RequestType::Generative:RequestType::TextEmbedder;
        string modelId = request["model"].get<string>();
        int admissionCycle = request["cycle"].get<int>();
        string prompt = request["prompt"].get<string>();
        string scriptedOutput = "";
        if (request.count("scripted_output") > 0) {
            scriptedOutput = request["scripted_output"].get<string>();
        }
        size_t maxOutputTokens = 0;
        if (request.count("max_output_tokens") > 0) {
            maxOutputTokens = request["max_output_tokens"].get<size_t>();
        }
        RequestConfig reqConfig{id, type, modelId, admissionCycle, prompt, scriptedOutput, maxOutputTokens};
        requestConfigs.push_back(reqConfig);
    }

    if (config.count("scheduling_policy") == 0) {
        throw invalid_argument("missing scheduling policy");
    }
    string policy = config["scheduling_policy"].get<string>();

    return Config{blockSize, gpuConfigs, modelConfigs, requestConfigs, policy};
}

void Server::clear() {
    for (std::size_t i = 0; i < models.size(); ++i) {
        delete models[i];
    }
    models.clear();

    for (std::size_t i = 0; i < nonSubmittedRequests.size(); ++i) {
        delete nonSubmittedRequests[i];
    }
    nonSubmittedRequests.clear();

    for (std::size_t i = 0; i < waitingRequests.size(); ++i) {
        delete waitingRequests[i];
    }
    waitingRequests.clear();

    for (std::size_t i = 0; i < activeRequests.size(); ++i) {
        delete activeRequests[i];
    }
    activeRequests.clear();
    activeGpuIndices.clear();

    delete policy;
    policy = nullptr;
}

const Model* Server::findModel(const std::string& modelId) const {
    for (std::size_t i = 0; i < models.size(); ++i) {
        if (models[i]->getId() == modelId) {
            return models[i];
        }
    }
    return nullptr;
}

void Server::copyFrom(const Server& other) {
    gpus = other.gpus;
    currentCycle = other.currentCycle;
    cacheHits = other.cacheHits;

    for (std::size_t i = 0; i < other.models.size(); ++i) {
        models.push_back(new Model(*other.models[i]));
    }

    for (std::size_t i = 0; i < other.nonSubmittedRequests.size(); ++i) {
        const Model* m = findModel(other.nonSubmittedRequests[i]->getModel().getId());
        nonSubmittedRequests.push_back(other.nonSubmittedRequests[i]->clone(*m));
    }

    for (std::size_t i = 0; i < other.waitingRequests.size(); ++i) {
        const Model* m = findModel(other.waitingRequests[i]->getModel().getId());
        waitingRequests.push_back(other.waitingRequests[i]->clone(*m));
    }

    for (std::size_t i = 0; i < other.activeRequests.size(); ++i) {
        const Model* m = findModel(other.activeRequests[i]->getModel().getId());
        activeRequests.push_back(other.activeRequests[i]->clone(*m));
        activeGpuIndices.push_back(other.activeGpuIndices[i]);
    }

    if (other.policy != nullptr) {
        policy = other.policy->clone();
    } else {
        policy = nullptr;
    }
}

Server::Server(std::string configPath)
    : gpus(),
      models(),
      nonSubmittedRequests(),
      waitingRequests(),
      activeRequests(),
      activeGpuIndices(),
      policy(nullptr),
      currentCycle(0),
      cacheHits(0) {
    Config cfg = readConfig(configPath);

    for (std::size_t i = 0; i < cfg.gpus.size(); ++i) {
        std::size_t blocksNum = cfg.gpus[i].memoryBytes / cfg.blockSize;
        gpus.emplace_back(blocksNum, cfg.blockSize);
    }

    for (std::size_t i = 0; i < cfg.models.size(); ++i) {
        models.push_back(new Model(cfg.models[i].id, cfg.models[i].embeddingSize));
    }

    if (cfg.policy == "arrivalOrder") {
        policy = new ArrivalOrderPolicy();
    } else if (cfg.policy == "shortestJob") {
        policy = new ShortestJobPolicy();
    } else if (cfg.policy == "longestPrefix") {
        policy = new LongestPrefixPolicy();
    } else {
        clear();
        throw std::invalid_argument("invalid scheduling policy");
    }

    for (std::size_t i = 0; i < cfg.requests.size(); ++i) {
        const RequestConfig& rc = cfg.requests[i];
        const Model* m = findModel(rc.modelId);
        if (m == nullptr) {
            clear();
            throw std::invalid_argument("unknown model id");
        }

        if (rc.type == RequestType::Generative) {
            nonSubmittedRequests.push_back(new GenerativeRequest(
                static_cast<int>(rc.id), *m, rc.admissionCycle, rc.prompt, rc.scriptedOutput, rc.maxOutputTokens));
        } else {
            nonSubmittedRequests.push_back(new EmbeddingRequest(
                static_cast<int>(rc.id), *m, rc.admissionCycle, rc.prompt));
        }
    }
}

Server::~Server() {
    clear();
}

Server::Server(const Server& other)
    : gpus(),
      models(),
      nonSubmittedRequests(),
      waitingRequests(),
      activeRequests(),
      activeGpuIndices(),
      policy(nullptr),
      currentCycle(0),
      cacheHits(0) {
    copyFrom(other);
}

Server& Server::operator=(const Server& other) {
    if (this != &other) {
        clear();
        copyFrom(other);
    }
    return *this;
}

Server::Server(Server&& other) noexcept
    : gpus(std::move(other.gpus)),
      models(std::move(other.models)),
      nonSubmittedRequests(std::move(other.nonSubmittedRequests)),
      waitingRequests(std::move(other.waitingRequests)),
      activeRequests(std::move(other.activeRequests)),
      activeGpuIndices(std::move(other.activeGpuIndices)),
      policy(other.policy),
      currentCycle(other.currentCycle),
      cacheHits(other.cacheHits) {
    other.gpus.clear();
    other.models.clear();
    other.nonSubmittedRequests.clear();
    other.waitingRequests.clear();
    other.activeRequests.clear();
    other.activeGpuIndices.clear();
    other.policy = nullptr;
    other.currentCycle = 0;
    other.cacheHits = 0;
}

Server& Server::operator=(Server&& other) noexcept {
    if (this != &other) {
        clear();
        gpus = std::move(other.gpus);
        models = std::move(other.models);
        nonSubmittedRequests = std::move(other.nonSubmittedRequests);
        waitingRequests = std::move(other.waitingRequests);
        activeRequests = std::move(other.activeRequests);
        activeGpuIndices = std::move(other.activeGpuIndices);
        policy = other.policy;
        currentCycle = other.currentCycle;
        cacheHits = other.cacheHits;

        other.gpus.clear();
        other.models.clear();
        other.nonSubmittedRequests.clear();
        other.waitingRequests.clear();
        other.activeRequests.clear();
        other.activeGpuIndices.clear();
        other.policy = nullptr;
        other.currentCycle = 0;
        other.cacheHits = 0;
    }
    return *this;
}

bool Server::step() {
    if (nonSubmittedRequests.empty() && waitingRequests.empty() && activeRequests.empty()) {
        return false;
    }

    std::vector<Request*> remainingNonSubmitted;
    for (std::size_t i = 0; i < nonSubmittedRequests.size(); ++i) {
        if (nonSubmittedRequests[i]->getAdmissionCycle() == currentCycle) {
            waitingRequests.push_back(nonSubmittedRequests[i]);
        } else {
            remainingNonSubmitted.push_back(nonSubmittedRequests[i]);
        }
    }
    nonSubmittedRequests = std::move(remainingNonSubmitted);

    if (!waitingRequests.empty()) {
        std::vector<const Request*> eligible(waitingRequests.begin(), waitingRequests.end());
        std::vector<int> order = policy->choose(eligible, gpus);
        std::vector<bool> removed(waitingRequests.size(), false);

        for (std::size_t k = 0; k < order.size(); ++k) {
            int idx = order[k];
            Request* req = waitingRequests[idx];

            bool canEverFit = false;
            std::size_t maxNeededMem = req->getMaxNeededMemory();
            for (std::size_t g = 0; g < gpus.size(); ++g) {
                if (gpus[g].getBlocksForMemory(maxNeededMem) <= gpus[g].getBlocksNum()) {
                    canEverFit = true;
                    break;
                }
            }

            if (!canEverFit) {
                std::cout << "rejected " << req->getId() << " cycle=" << currentCycle << "\n";
                delete req;
                removed[idx] = true;
                continue;
            }

            int bestGpu = -1;
            std::size_t bestCachedBlocks = 0;
            std::size_t bestNeededSlots = 0;

            std::vector<std::string> cacheable = req->getCacheableTokens();
            const Model& reqModel = req->getModel();

            for (std::size_t g = 0; g < gpus.size(); ++g) {
                std::size_t cachedBlocks = 0;
                std::size_t idleCachedBlocks = 0;

                if (!cacheable.empty()) {
                    PrefixMatch match = gpus[g].findLongestCachedPrefix(
                        reqModel.getId(), reqModel.getEmbeddingSize(), cacheable);
                    cachedBlocks = match.blockIds.size();
                    for (std::size_t b = 0; b < match.blockIds.size(); ++b) {
                        if (gpus[g].isBlockIdle(match.blockIds[b])) {
                            ++idleCachedBlocks;
                        }
                    }
                }

                std::size_t newBlocks = gpus[g].getBlocksForMemory(req->getNeededMemory(gpus[g]));
                std::size_t neededSlots = newBlocks + idleCachedBlocks;

                if (neededSlots <= gpus[g].availableSlots()) {
                    bool better = false;
                    if (bestGpu == -1) {
                        better = true;
                    } else if (cachedBlocks != bestCachedBlocks) {
                        better = (cachedBlocks > bestCachedBlocks);
                    } else if (neededSlots != bestNeededSlots) {
                        better = (neededSlots < bestNeededSlots);
                    }

                    if (better) {
                        bestGpu = static_cast<int>(g);
                        bestCachedBlocks = cachedBlocks;
                        bestNeededSlots = neededSlots;
                    }
                }
            }

            if (bestGpu != -1) {
                if (!cacheable.empty()) {
                    std::size_t bestSrcLen = bestCachedBlocks;
                    int bestSrc = -1;
                    std::vector<std::size_t> bestSrcBlocks;

                    for (std::size_t g = 0; g < gpus.size(); ++g) {
                        if (static_cast<int>(g) == bestGpu) {
                            continue;
                        }
                        PrefixMatch otherMatch = gpus[g].findLongestCachedPrefix(
                            reqModel.getId(), reqModel.getEmbeddingSize(), cacheable);
                        if (otherMatch.blockIds.size() > bestSrcLen) {
                            bestSrcLen = otherMatch.blockIds.size();
                            bestSrc = static_cast<int>(g);
                            bestSrcBlocks = otherMatch.blockIds;
                        }
                    }

                    if (bestSrc != -1) {
                        gpus[bestGpu].copyMemoryFromOtherGPU(gpus[bestSrc], bestSrcBlocks);
                    }
                }

                req->reserveMemory(gpus[bestGpu]);

                if (!cacheable.empty()) {
                    PrefixMatch finalMatch = gpus[bestGpu].findLongestCachedPrefix(
                        reqModel.getId(), reqModel.getEmbeddingSize(), cacheable);
                    cacheHits += finalMatch.blockIds.size();
                }

                activeRequests.push_back(req);
                activeGpuIndices.push_back(static_cast<std::size_t>(bestGpu));
                removed[idx] = true;
            }
        }

        std::vector<Request*> remainingWaiting;
        for (std::size_t i = 0; i < waitingRequests.size(); ++i) {
            if (!removed[i]) {
                remainingWaiting.push_back(waitingRequests[i]);
            }
        }
        waitingRequests = std::move(remainingWaiting);
    }

    std::vector<Request*> stillActive;
    std::vector<std::size_t> stillActiveGpus;

    for (std::size_t i = 0; i < activeRequests.size(); ++i) {
        Request* req = activeRequests[i];
        std::size_t gpuIdx = activeGpuIndices[i];

        req->act(gpus[gpuIdx]);

        if (req->finished()) {
            std::cout << "finished " << req->getId()
                      << " cycle=" << currentCycle
                      << " gpu=" << gpuIdx
                      << ": " << req->getOutput() << "\n";
            req->deallocateMemory(gpus[gpuIdx]);
            delete req;
        } else {
            stillActive.push_back(req);
            stillActiveGpus.push_back(gpuIdx);
        }
    }

    activeRequests = std::move(stillActive);
    activeGpuIndices = std::move(stillActiveGpus);

    ++currentCycle;
    return true;
}

void Server::serve() {
    while (step()) {}

    std::size_t totalEvictions = 0;
    for (std::size_t i = 0; i < gpus.size(); ++i) {
        totalEvictions += gpus[i].getEvictions();
    }

    std::cout << "summary: cycles=" << currentCycle
              << " cache_hits=" << cacheHits
              << " evictions=" << totalEvictions << "\n";
}