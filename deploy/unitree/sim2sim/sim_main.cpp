// Simulation-only entry point for the G1 controller.
#include <atomic>
#include <iostream>
#include "FSM/CtrlFSM.h"
#include "FSM/State_Passive.h"
#include "FSM/State_FixStand.h"
#include "State_Mimic.h"

std::unique_ptr<LowCmd_t> FSMState::lowcmd;
std::shared_ptr<LowState_t> FSMState::lowstate;
std::shared_ptr<Keyboard> FSMState::keyboard;

// Consume each request once, even if invalid for the current state.
static std::atomic<int> requested{0};
static void add_terminal_controls(CtrlFSM& fsm) {
    for (const auto& state : fsm.states) {
        const auto from = state->getStateString();
        // Only the FSM thread accesses this snapshot during a transition check.
        auto command = std::make_shared<int>(0);
        state->registered_checks.emplace_back([command] {
            *command = requested.exchange(0);
            return false;
        }, 0);
        for (const auto& target : {"Passive", "FixStand", "Velocity", "Mimic_Gangnam_Style"}) {
            const std::string to = target;
            if (to != "Passive" && !(from == "Passive" && to == "FixStand") &&
                !(from == "FixStand" && to == "Velocity") &&
                !(from == "Velocity" && to == "Mimic_Gangnam_Style") &&
                !(from == "Mimic_Gangnam_Style" && to == "Velocity")) continue;
            const int id = FSMStringMap.right.at(to);
            state->registered_checks.emplace_back([command, id] { return *command == id; }, id);
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 1) return 1;
    param::helper(argc, argv);
    unitree::robot::ChannelFactory::Instance()->Init(42, "lo");
    auto existing = std::make_shared<unitree::robot::g1::subscription::LowCmd>();
    FSMState::lowstate = std::make_shared<LowState_t>();
    spdlog::info("Waiting for local G1 simulation (lo, domain 42)");
    usleep(300000);
    FSMState::lowstate->wait_for_connection();
    if (!existing->isTimeout() || FSMState::lowstate->msg_.mode_machine() != 5) {
        spdlog::error("Conflicting controller or unexpected G1 mode");
        return 1;
    }
    existing.reset();
    FSMState::lowcmd = std::make_unique<LowCmd_t>();
    FSMState::lowcmd->msg_.mode_machine() = 5;
    auto fsm = std::make_unique<CtrlFSM>(param::config["FSM"]);
    add_terminal_controls(*fsm);
    fsm->start();
    std::cout << "Enter stand / walk / dance / passive followed by Enter. Ctrl+C exits." << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "stand") requested = FSMStringMap.right.at("FixStand");
        else if (line == "walk") requested = FSMStringMap.right.at("Velocity");
        else if (line == "dance") requested = FSMStringMap.right.at("Mimic_Gangnam_Style");
        else if (line == "passive") requested = FSMStringMap.right.at("Passive");
        else std::cout << "Use stand / walk / dance / passive" << std::endl;
    }
    std::_Exit(0);
}
