# VisionDart

## Report

The report can be found [here](./Report.pdf)

## Overview

Repository structure:

- Notebooks: They are used to generate the dataset, train the models, and check the predictions.
- `./dataset`: Contains the dataset with images and labels and the yaml files for training
- `./kfold_dataset`: Will contain the kfold dataset with images and labels.

## Download the dataset

The dataset can be downloaded from [here](https://ieee-dataport.org/open-access/deepdarts-dataset#)

## Prepare the dataset

`1_images.ipynb`: To prepare the dataset images

`1_labels.ipynb`: To prepare the dataset labels

`1_circle.ipynb`: To visualize the dataset segmentation labels

`2_divide_train_test.ipynb`: To divide the dataset into train and test sets

## Train the models

`3_train_kfold.ipynb`: To train the detection models using k-fold cross-validation

`3_train_kfold_seg.ipynb`: To train the segmentation models using k-fold cross-validation

## Predict with the models

`4_predict.ipynb`: To check the predictions of the models

## Validate the models

`5_calc_stats_kfold.ipynb`: To extract the statistics of the models trained with k-fold cross-validation

`5_validation_score.ipynb`: To calculate the custom statistics of the models trained with k-fold cross-validation

## Test the models

`6_test_score.ipynb`: To test the models on the test set and calculate the custom statistics