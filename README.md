# HEGNN-SAC: Scaling HLS Design Space Exploration with Hyperbolic Embeddings and Reward-Centered Reinforcement Learning

## 📋 Content
* [About the Project](#about-the-project)
* [Project File Tree](#project-file-tree)
* [Required Environment](#required-environment)


## 🎯 About the Project

This project presents an end-to-end framework for HLS design optimization. The framework replaces traditional HLS tools with a deep learning-based predictor that leverages hyperbolic embeddings to estimate QoR efficiently. It further integrates the proposed RCSAC algorithm, which employs a reward-centering mechanism and entropy-regularized soft actor-critic to enable stable and efficient design space exploration (DSE). Finally, the trained predictor evaluates candidate designs to obtain approximate Pareto-optimal solutions.


<img width="1412" height="714" alt="image" src="https://github.com/user-attachments/assets/eb4b7922-434c-4a97-9f3c-0b5ececb0b53" />




## 🌟Contribution



we have developed the "HEGNN-RCSAC" framework. Our main contributions are summarized as follows:

### 1. **HEGNN Prediction Model**
We propose a hyperbolic embedding-based GNN (HEGNN) that performs message passing directly in a hyperbolic space, which better preserves hierarchical graph structures and improves prediction accuracy.

### 2. **Reward Centering Mechanism**
We introduce a value-based reward centering mechanism that subtracts the mean reward to stabilize learning under high discount factors, enhancing efficiency in HLS DSE.

### 3. **RCSAC DSE Algorithm**
We propose RCSAC, a reward-centered maximum-entropy RL policy that efficiently and stably identifies approximately Pareto-optimal designs in high-dimensional HLS design spaces.



## 📂 Project File Tree

```
HEGNN-RCSAC/
│
├── dse_database/                  # Database, graphs, codes to generate/analyze them
│   ├── graphs/
│   ├── codes/
│   └── analysis/
│
│
├── save_models_and_data/          # Model weights and CDFG generation files
│   ├── trained_models/
│   └── generated_data/
│
├── src/                           # Source codes for model definition, training, and DSE execution
│   ├── config.py                  # Configuration settings
│   ├── config_ds.py               
│   ├── main.py                   
│   ├── model.py                   # Model definitions
│   ├── a_SAC_Network_Ver.py       # RCSAC Network
│   ├── a_SacExplorer.py           # RCSAC explorer
│   ├── a_Sac_Agent.py             # RCSAC Agent
│   ├── dse.py
│   ├── Ironman.py              
│   ├── Ironman_pg.py
│   ├── lattice.py
│   ├── metaexplorer.py          
│   ├── parallel_run_tool_dse.py   
│   ├── parameter.py               
│   ├── programl_data.py           
│   ├── result.py                  
│   ├── saver.py                  
│   ├── train.py                   # Training procedures
│   └── utils.py                   # Utility functions
└── README.md
```

## 🔧 Required Environment

### Operating System
- **OS**: Linux

### Software Dependencies
- **Python**: 3.9.0
- **PyTorch**: 2.1.0+cu121
- **PyTorch Geometric**: 2.2.0
- **NumPy**: 1.23.5
- **networkx**: 2.2


**Note**: This is an academic research project. Please refer to the paper for detailed methodology and experimental results.
