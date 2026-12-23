// Deterministic, simulation-only test. Reuse the deployment observation and action code.
#include "State_Mimic.h"
#include <mujoco/mujoco.h>
#include <fstream>
#include <filesystem>

std::unique_ptr<LowCmd_t> FSMState::lowcmd;
std::shared_ptr<LowState_t> FSMState::lowstate;
std::shared_ptr<Keyboard> FSMState::keyboard;

struct SimRobot : isaaclab::Articulation {
    mjData* d;
    explicit SimRobot(mjData* d_) : d(d_) {}
    void update() override {
        data.root_quat_w = Eigen::Quaternionf(d->qpos[3], d->qpos[4], d->qpos[5], d->qpos[6]);
        data.projected_gravity_b = data.root_quat_w.conjugate() * data.GRAVITY_VEC_W;
        for(int i=0;i<3;++i) data.root_ang_vel_b[i]=d->qvel[3+i];
        for(int i=0;i<29;++i) {
            int j=data.joint_ids_map[i];
            data.joint_pos[i]=d->qpos[7+j];
            data.joint_vel[i]=d->qvel[6+j];
        }
    }
};

int main(int argc, char** argv) {
    if(argc!=2) return 2;
    const std::filesystem::path root(argv[1]);
    auto scene=YAML::LoadFile(root/"sim/config.yaml")["robot_scene"].as<std::string>();
    char error[2048]{};
    auto m=mj_loadXML(scene.c_str(),nullptr,error,sizeof(error));
    if(!m) throw std::runtime_error(error);
    if(m->nu!=29 || m->nq!=36 || m->nv!=35) return 2;
    auto d=mj_makeData(m);
    auto robot=std::make_shared<SimRobot>(d);
    auto cfg=YAML::LoadFile(root/"controller/config/config.yaml")["FSM"]["Mimic_Gangnam_Style"];
    auto dir=root/"controller"/cfg["policy_dir"].as<std::string>();
    auto& motion=State_Mimic::motion;
    motion=std::make_shared<State_Mimic::MotionLoader_>(
        root/"controller"/cfg["motion_file"].as<std::string>(),cfg["fps"].as<float>());
    isaaclab::ManagerBasedRLEnv env(YAML::LoadFile(dir/"params/deploy.yaml"),robot);
    env.alg=std::make_unique<isaaclab::OrtRunner>(dir/"exported/policy.onnx");
    int substeps=std::lround(env.step_dt/m->opt.timestep);
    if(std::abs(substeps*m->opt.timestep-0.02)>1e-7) return 2;
    auto& a=robot->data;
    bool passed=true;
    for(int frame : {5,260}) {
        mj_resetData(m,d);
        std::ifstream in(root/("reset_"+std::to_string(frame)+".txt"));
        double x[71];
        for(double& value:x) if(!(in>>value)) throw std::runtime_error("Run prepare.py first");
        std::copy_n(x,7,d->qpos);
        std::copy_n(x+7,3,d->qvel);
        double inverse[4];
        mju_negQuat(inverse,x+3);
        mju_rotVecQuat(d->qvel+3,x+10,inverse);
        for(int i=0;i<29;++i) {
            int j=a.joint_ids_map[i];
            d->qpos[7+j]=x[13+i];
            d->qvel[6+j]=x[42+i];
        }
        mj_forward(m,d);
        robot->update();
        motion->reset(a,frame/50.f);
        env.reset();
        int count=frame==5 ? 1618-frame : 1015;
        std::ofstream log(root/("rollout_"+std::to_string(frame)+".csv"));
        log<<"step,time,height,tilt_deg,joint_mae_deg,max_abs_target_rad\n";
        double peak=0,total=0;
        int steps=0;
        for(int k=0;k<count;++k) {
            motion->update((frame+k)/50.f);
            env.step();
            auto target=env.action_manager->processed_actions();
            auto ref=motion->joint_pos();
            double mae=0,largest=0;
            for(int i=0;i<29;++i) {
                if(!std::isfinite(target.at(i))) throw std::runtime_error("Invalid target");
                mae+=std::abs(a.joint_pos[i]-ref[int(a.joint_ids_map[i])])*180/M_PI/29;
                largest=std::max(largest,std::abs(double(target[i])));
            }
            for(int s=0;s<substeps;++s) {
                for(int i=0;i<29;++i) {
                    int j=a.joint_ids_map[i];
                    d->ctrl[j]=a.joint_stiffness[j]*(target[i]-d->qpos[7+j])-a.joint_damping[j]*d->qvel[6+j];
                }
                mj_step(m,d);
            }
            robot->update();
            double tilt=std::acos(std::clamp(-a.projected_gravity_b.z(),-1.f,1.f));
            peak=std::max(peak,tilt);
            log<<k<<','<<d->time<<','<<d->qpos[2]<<','<<tilt*180/M_PI<<','<<mae<<','<<largest<<'\n';
            total+=mae;
            ++steps;
            if(!std::isfinite(tilt) || tilt>1.0 || d->qpos[2]<0.35 || std::abs(d->time-steps*0.02)>1e-5) {
                passed=false;
                break;
            }
        }
        std::cout<<"frame "<<frame<<" steps "<<steps<<"/"<<count<<" peak tilt "<<peak*180/M_PI
                 <<" deg, joint MAE "<<total/steps<<" deg, final height "<<d->qpos[2]<<std::endl;
    }
    mj_deleteData(d);
    mj_deleteModel(m);
    return passed ? 0 : 1;
}
