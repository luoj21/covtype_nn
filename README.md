### Predicting Forest Covertypes using Neural Networks

A basic neural network used to predict forest covertypes from the [UCI Machine Learning Repository Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype)

-----

To get started:
- Do ```git clone https://github.com/luoj21/covtype_nn.git```
- Navigate to the ```Dockerfile``` and modify the ```WORKDIR``` to be your current working directory
- Navigate to the ```params.json``` and modify the parameters as deemed fit
- Build the docker image with
```bash
docker build -t cov-type-nn .
```
- Run the docker container:
```bash
docker run cov-type-nn
```

- To stop the docker container run:
```bash
docker stop cov-type-nn
```


-----