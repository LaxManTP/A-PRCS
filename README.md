\######################

\## Tommy Peer

\## A-PRCS

\######################



Anti-Poaching Response Companion System (A-PRCS) is an AI powered environmental surveillance and alert system made to assist conservation groups in low infrastructure areas. Meerkat(RPI 02w), the forward deployed edge sensing node uses YOLO26n trained on African wildlife, firearms and people to analyze the risk of a scene. Meerkat then relays the risk scores back to Ivor(RPI 4/5), which is a cyberdeck carried by field operators to interface with the sensors.



Current Stage: Rebuilding early stage Meerkat. Initially training on African wildlife and pistols



Future Stages:

* Add people and rifle to Meerkat application
* Improve risk score logging
* Ivor
* Initial Comms
* Secure system
* Investigate housing options for computers



Datasets Cited:

People Dataset

\-TBD

\-Experimenting with labeling the humans in the pistol dataset



Rifle Dataset

\-TBD



Pistol Dataset

\-Provided by \[University of Grenada](https://sci2s.ugr.es/weapons-detection#RP)

License: Public Domain



African Wildlife Dataset

@dataset{Ferreira\_African\_Wildlife\_Ultralytics\_Adaptation\_2024,
author  = {Ferreira, Bianca},
title   = {African Wildlife Detection Dataset (Ultralytics YOLO Adaptation)},
url     = {https://docs.ultralytics.com/datasets/detect/african-wildlife/},
note    = {Original dataset by Bianca Ferreira; adapted for Ultralytics YOLO by Glenn Jocher and Muhammad Rizwan Munawar},
license = {AGPL-3.0},
version = {1.0.0},
year    = {2024}
}

