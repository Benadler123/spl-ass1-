#include "SchedulingPolicy.h"
#include "Request.h"
#include "GPU.h"
#include "Model.h"
#include <algorithm>

std::vector<int> ArrivalOrderPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {
    (void)gpus;
    std::vector<int> indices(eligible.size());
    for (std::size_t i = 0; i < eligible.size(); ++i) {
        indices[i] = static_cast<int>(i);
    }

    std::sort(indices.begin(), indices.end(), [&eligible](int a, int b) {
        if (eligible[a]->getAdmissionCycle() != eligible[b]->getAdmissionCycle()) {
            return eligible[a]->getAdmissionCycle() < eligible[b]->getAdmissionCycle();
        }
        return eligible[a]->getId() < eligible[b]->getId();
    });

    return indices;
}

SchedulingPolicy* ArrivalOrderPolicy::clone() const {
    return new ArrivalOrderPolicy(*this);
}

std::vector<int> ShortestJobPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {
    std::vector<int> indices(eligible.size());
    std::vector<std::size_t> blocksNeeded(eligible.size(), 0);

    for (std::size_t i = 0; i < eligible.size(); ++i) {
        indices[i] = static_cast<int>(i);
        if (!gpus.empty()) {
            blocksNeeded[i] = gpus[0].getBlocksForMemory(eligible[i]->getMaxNeededMemory());
        }
    }

    std::sort(indices.begin(), indices.end(), [&eligible, &blocksNeeded](int a, int b) {
        if (blocksNeeded[a] != blocksNeeded[b]) {
            return blocksNeeded[a] < blocksNeeded[b];
        }
        return eligible[a]->getId() < eligible[b]->getId();
    });

    return indices;
}

SchedulingPolicy* ShortestJobPolicy::clone() const {
    return new ShortestJobPolicy(*this);
}

std::vector<int> LongestPrefixPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {
    std::vector<int> indices(eligible.size());
    std::vector<std::size_t> maxPrefix(eligible.size(), 0);

    for (std::size_t i = 0; i < eligible.size(); ++i) {
        indices[i] = static_cast<int>(i);
        std::vector<std::string> tokens = eligible[i]->getCacheableTokens();
        if (!tokens.empty()) {
            const Model& model = eligible[i]->getModel();
            std::size_t bestH = 0;
            for (std::size_t g = 0; g < gpus.size(); ++g) {
                PrefixMatch match = gpus[g].findLongestCachedPrefix(model.getId(), model.getEmbeddingSize(), tokens);
                if (match.matchedTokens > bestH) {
                    bestH = match.matchedTokens;
                }
            }
            maxPrefix[i] = bestH;
        }
    }

    std::sort(indices.begin(), indices.end(), [&eligible, &maxPrefix](int a, int b) {
        if (maxPrefix[a] != maxPrefix[b]) {
            return maxPrefix[a] > maxPrefix[b];
        }
        return eligible[a]->getId() < eligible[b]->getId();
    });

    return indices;
}

SchedulingPolicy* LongestPrefixPolicy::clone() const {
    return new LongestPrefixPolicy(*this);
}