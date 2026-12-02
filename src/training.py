######################
## Tommy Peer
## A-PRCS
## Model Training
######################

import torch
from ultralytics import YOLO

print(torch.__version__)

def meerkatTraining():
    model = YOLO('yolo26n.pt')

    results = model.train(
        data = 'C:/cyberEng/integrationDoneRight/aprcs/datasets/fullSet/fullSet.yaml',
        epochs = 100,
        imgsz = 320,
        batch = 32,
        patience = 20,
        device = '0',
        project = 'runs/training',
        name = 'meerkat00' #change to meerkat02 with next session

    )

    model.val()


if __name__ == '__main__':
    meerkatTraining()