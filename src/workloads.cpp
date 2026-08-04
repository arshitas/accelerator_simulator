#include "aars/simulator.hpp"

#include <initializer_list>
#include <utility>

namespace aars {
namespace {

constexpr std::size_t mib(std::size_t value) {
    return value * 1024 * 1024;
}

Workload make_workload(
    std::string name,
    std::initializer_list<std::size_t> tensor_sizes_mib,
    std::initializer_list<KernelSpec> kernels) {
    Workload workload;
    workload.name = std::move(name);
    std::size_t tensor_index = 0;
    for (const std::size_t size : tensor_sizes_mib) {
        workload.tensors.push_back(
            {"tensor_" + std::to_string(tensor_index++), mib(size)});
    }
    workload.kernels.assign(kernels.begin(), kernels.end());
    return workload;
}

}  // namespace

std::vector<Workload> create_ai_workloads() {
    return {
        make_workload("ResNet-50 inference", {96, 64, 32}, {
            {"convolution", 4.8, 36, {}},
            {"batch_norm_relu", 1.7, 14, {0}},
            {"classifier", 1.2, 10, {1}},
        }),
        make_workload("BERT encoder", {128, 128, 64}, {
            {"attention", 5.1, 40, {}},
            {"layer_norm", 1.3, 12, {0}},
            {"feed_forward", 3.9, 32, {1}},
        }),
        make_workload("GPT token generation", {192, 96, 32}, {
            {"kv_attention", 3.4, 28, {}},
            {"mlp", 4.2, 34, {0}},
            {"sampling", 0.8, 8, {1}},
        }),
        make_workload("Stable Diffusion UNet", {256, 192, 128}, {
            {"downsample", 6.0, 42, {}},
            {"cross_attention", 4.7, 30, {0}},
            {"upsample", 5.5, 38, {1}},
        }),
        make_workload("Whisper transcription", {96, 96, 48}, {
            {"mel_encoder", 3.3, 24, {}},
            {"transformer", 4.6, 36, {0}},
            {"decoder", 2.2, 18, {1}},
        }),
        make_workload("Graph neural network", {80, 64, 64}, {
            {"neighbor_gather", 2.7, 18, {}},
            {"message_passing", 4.1, 30, {0}},
            {"aggregation", 2.4, 20, {1}},
        }),
        make_workload("Recommendation ranking", {160, 80, 32}, {
            {"embedding_lookup", 2.1, 16, {}},
            {"feature_interaction", 3.8, 28, {0}},
            {"ranking_mlp", 2.9, 22, {1}},
        }),
        make_workload("Vision Transformer", {128, 96, 64}, {
            {"patch_embedding", 2.8, 22, {}},
            {"self_attention", 4.9, 38, {0}},
            {"projection", 2.0, 16, {1}},
        }),
        make_workload("Llama fine-tuning step", {384, 256, 128}, {
            {"forward", 6.8, 44, {}},
            {"backward", 8.2, 46, {0}},
            {"optimizer", 2.5, 20, {1}},
        }),
        make_workload("YOLO object detection", {112, 80, 48}, {
            {"backbone", 4.5, 34, {}},
            {"feature_pyramid", 3.1, 24, {0}},
            {"nms", 1.1, 10, {1}},
        }),
    };
}

}  // namespace aars