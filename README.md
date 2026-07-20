# California Housing Data Analysis

## Overview

This project automates the retrieval, extraction, and exploratory data analysis of the California Housing dataset.

## Dependencies

The script relies on the following standard Python libraries and data science packages:

* pandas


* numpy


* matplotlib.pyplot


* seaborn


* pathlib, tarfile, and urllib.request



## Project Workflow

1. **Data Acquisition**: The script programmatically fetches a compressed housing dataset (`housing.tgz`) from a remote repository, creates a local `input_files` directory if it does not exist, and extracts the contents to yield `housing.csv`.


2. **Data Inspection**: The CSV is loaded into a Pandas DataFrame, where the initial rows are previewed to verify features such as geographical coordinates, room counts, and median income.


3. **Structural Analysis**: An evaluation of the dataset's structure confirms a total of 20,640 entries across 10 columns. It also identifies exactly 207 missing values within the `total_bedrooms` column.


4. **Feature Categorization**: The features are systematically separated into categorical columns (`ocean_proximity`), numerical columns, and the target label (`median_house_value`).


5. **Visualization**: Histograms utilizing 50 bins are generated for all numerical variables to assess data distribution and scaling.



## Key Observations and Recommended Preprocessing

The exploratory analysis generated the following insights regarding necessary data transformations:

* **Value Capping**: `median_income` is scaled down by $10,000 and capped at a value of 15. Similarly, `housing_median_age` is capped at 50 years, and `median_house_value` is capped at 500,000. Removing these capped values is recommended before training predictive models.


* **Distribution Skewness**: Several features, specifically `total_rooms`, `total_bedrooms`, `population`, `households`, and `median_income`, exhibit heavy right-skewness. Applying a log transformation to these variables is advised to normalize the distributions.