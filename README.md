# Channel Estimation using Deep Learning
Course Project - Deep Learning (CentraleSupélec)\
Here we use the dataset ChanEst - https://data.mendeley.com/datasets/8w3zjj8hzc/1.\
The goal of the first experiment is to implement two models to learn channel estimation on this dataset.
1. MLP - Multi-layer Perceptron
2. CNN - Convolutional Neural Network\
Our goal is to perform experiments to compare their performance for channel estimation by varying hyperparameters and computing a few selected metrics.
## How to use this repository 
Put the ChanEst dataset in HDF5 (`.h5`) format next to `main.py`. The default
filename is `6G_ChanEst_Dataset_10k_Samples.h5`. If it is stored elsewhere,
pass its path with `--data`.
### Structure
CNN module - cnn.py\
MLP module - multiLayerPerceptron.py\
Data processing module - data_processing.py\
main.py
### Requirements 
Install the requirements as follows:
```bash
pip install -r requirements.txt
``` 
 Or use conda instead of pip if you are using a conda environment. If any packages are not installed correctly they can be directly installed as:

 ```bash
 pip install <package name>
 ```
### Data Processing module
It has functions defined for extracting data from the .h5 file and a function for splitting data into train and test sets.
### CNN and MLP module
Each of them have functions defined for model design, training and evaluation.\
Evaluation reports MSE and NMSE. Training uses MSE loss by default.
### Running the main method
The script selects CUDA, Apple MPS, or CPU automatically. From the repository
folder, run:
```bash
python main.py
```
To specify another dataset location or adjust the run:
```bash
python main.py --data "C:\path\to\dataset.h5" --batch-size 64 --epochs 10
```
The dataset split is repeatable by default; change it with `--seed`.
## Results observed:
The initial experiment reported a lower NMSE for the CNN than the MLP. Further
experiments can compare additional hyperparameters and metrics.
