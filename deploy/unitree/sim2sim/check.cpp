// Offline verification only. Does not initialize DDS or open a viewer.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <vector>
#include <yaml-cpp/yaml.h>
#include <mujoco/mujoco.h>
#include "isaaclab/algorithms/algorithms.h"

namespace fs = std::filesystem;
void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

int main(int argc, char** argv) {
    check(argc == 2, "Pass the local directory");
    const fs::path root(argv[1]);
    auto sim = YAML::LoadFile((root / "sim/config.yaml").string());
    check(sim["interface"].as<std::string>() == "lo" && sim["domain_id"].as<int>() == 42, "Unsafe DDS settings");
    char error[2048]{};
    auto* model = mj_loadXML(sim["robot_scene"].as<std::string>().c_str(), nullptr, error, sizeof(error));
    check(model != nullptr, error);
    check(model->nu == 29 && model->nq == 36 && model->nv == 35, "G1 scene mismatch");
    for (int i=0; i<model->nu; ++i)
        check(model->actuator_trnid[2*i] == i+1, "Actuator order mismatch");
    auto* data = mj_makeData(model);
    mj_forward(model, data);
    std::cout << "MuJoCo " << mj_versionString() << " G1 scene: " << model->nu << " actuators\n";
    mj_deleteData(data);
    mj_deleteModel(model);
    auto fsm = YAML::LoadFile((root / "controller/config/config.yaml").string())["FSM"];
    std::ifstream vectors(root / "test_vectors.bin", std::ios::binary);
    for (std::string state : {"Velocity", "Mimic_Gangnam_Style"}) {
        fs::path dir = root / "controller" / fsm[state]["policy_dir"].as<std::string>();
        auto cfg = YAML::LoadFile((dir / "params/deploy.yaml").string());
        const bool mimic = state != "Velocity";
        int size = mimic ? 154 : 480;
        int n = 0;
        for (auto item : cfg["observations"])
            n += item.second["scale"].size() * std::max(1,item.second["history_length"].as<int>(1));
        check(n == size, "Observation size mismatch");
        check(cfg["joint_ids_map"].size()==29, "Joint map mismatch");
        auto path = (dir / "exported/policy.onnx").string();
        isaaclab::OrtRunner policy(path);
        std::vector<float> obs(size), expected(29);
        float max_error = 0;
        for (int i=0;i<(mimic ? 32 : 1);++i) {
            if (mimic) {
                vectors.read(reinterpret_cast<char*>(obs.data()),size*sizeof(float));
                vectors.read(reinterpret_cast<char*>(expected.data()),29*sizeof(float));
                check(bool(vectors), "Missing test vectors");
            }
            auto out = policy.act({{"obs",obs}});
            check(out.size()==29,"Wrong action count");
            for (int j=0;j<29;++j) {
                check(std::isfinite(out[j]),"Invalid action");
                if (mimic) max_error=std::max(max_error,std::abs(out[j]-expected[j]));
            }
        }
        std::cout << state << ": " << size << " -> 29";
        if (mimic) std::cout << ", 32 samples, max abs diff " << max_error;
        std::cout << std::endl;
        check(max_error<1e-4f, "PyTorch/ONNX mismatch");
    }
}
