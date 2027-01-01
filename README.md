# Predicting Forest Covertypes using Neural Networks

A basic neural network used to predict forest covertypes from the [UCI Machine Learning Repository Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype). This is a lightweight neural network and thus is packaged in a 
docker container that is CPU-only.

-----

## Getting Started:
- Do ```git clone https://github.com/luoj21/covtype_nn.git```
- Cd into the repository (```cd .../covtype_nn```) to set it as your current working directory
- Open the ```Dockerfile``` and modify the ```WORKDIR``` to be the current working directory
- Navigate to the ```params.json``` and modify the parameters as deemed fit
    - ```data_path```: String - Path to the Covtype csv file
    - ```model_name```: String - User defined name of the model
    - ```only_train```: Bool - Determines if ```main.py``` will run inference or not
    - ```model_params```:
        - ```batch_size```: Int - Batch Size
        - ```num_epochs```: Int - Number of training epochs
        - ```train_size```: Float - Proportion of data to be used in training, must be between 0-1
        - ```val_size```: Float - Proportion of data to be used in validation, must be between 0-1
        - ```learning_rate```: Float - Learning rate for optimizer

## Docker Setup:
- Build the docker image with
```bash
docker build -t cov-type-nn:version_number .
```

## Running the Container:
To run the Docker container, run
```bash
docker run -d -v /../../covtype_nn:/../../covtype_nn cov-type-nn:version_number
```
to mount a volume that maps storage between the container and local working directory on your computer. The paths
for the container and the working directory should be same

Optionally, to analyze the interactive shell inside the container, run
```bash
docker exec -it < container_id > /bin/bash
```

## Exiting:
To leave a interactive Docker shell, type
```bash
exit
```
Otherwise, once you are done running the model, remove all docker containers, and the docker image can be deleted with
```bash
docker rmi cov-type-nn:version_number
```


-----