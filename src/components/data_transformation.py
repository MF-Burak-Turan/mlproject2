import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler, FunctionTransformer
from src.utils import save_object

from src.exception import CustomException
from src.logger import logging
import os

def add_bmi_category(X):
    """
    X: Dataframe
    This function adds a new column to a X
    """
    df = pd.DataFrame(X).copy()
    
    def categorize(BMI):
        if BMI < 18.5: return 'Underweight'
        elif 18.5 <= BMI < 25: return 'Normal'
        elif 25 <= BMI < 30: return 'Overweight'
        else: return 'Obese'
        
    df['BMI_Cat'] = df.iloc[:, 5].apply(categorize)
    
    return df

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path=os.path.join('artifacts',"proprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config=DataTransformationConfig()

    def get_data_transformer_object(self, numerical_columns, categorical_columns): # Parametreleri buraya ekledik
        '''
        This function is responsible for data transformation
        '''
        try:
            num_pipeline= Pipeline(
                steps=[
                ("imputer",SimpleImputer(strategy="median")),
                ("scaler",RobustScaler())
                ]
            )

            cat_pipeline=Pipeline(
                steps=[
                ("imputer",SimpleImputer(strategy="most_frequent")),
                ("one_hot_encoder",OneHotEncoder()),
                ("scaler",StandardScaler(with_mean=False))
                ]
            )

            logging.info(f"Categorical columns: {categorical_columns}")
            logging.info(f"Numerical columns: {numerical_columns}")

            preprocessor=ColumnTransformer(
                [
                ("num_pipeline",num_pipeline,numerical_columns),
                ("cat_pipelines",cat_pipeline,categorical_columns)
                ]
            )

            return preprocessor
        
        except Exception as e:
            raise CustomException(e,sys)
        
    def initiate_data_transformation(self,train_path,test_path):

        try:
            train_df=pd.read_csv(train_path)
            test_df=pd.read_csv(test_path)

            logging.info("Read train and test data completed")

            target_column_name="Has_Hypertension"
            
            columns_to_drop = [target_column_name, "BP_History"]
            
            input_feature_train_df = train_df.drop(columns=columns_to_drop, axis=1)
            target_feature_train_df=train_df[target_column_name]

            input_feature_test_df = test_df.drop(columns=columns_to_drop, axis=1)
            target_feature_test_df=test_df[target_column_name]
            
            logging.info("Label Encoding")
            label_encoder = LabelEncoder()
            target_feature_train_df = label_encoder.fit_transform(target_feature_train_df)
            target_feature_test_df = label_encoder.fit_transform(target_feature_test_df)

            numerical_columns = input_feature_train_df.select_dtypes(include=['number']).columns.tolist()
            categorical_columns = input_feature_train_df.select_dtypes(include=['object']).columns.tolist()
            logging.info("Obtaining preprocessing object with dynamic columns")

            preprocessing_obj=self.get_data_transformer_object(
                numerical_columns=numerical_columns, 
                categorical_columns=categorical_columns
            )

            logging.info(
                f"Applying preprocessing object on training dataframe and testing dataframe."
            )

            input_feature_train_arr=preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr=preprocessing_obj.transform(input_feature_test_df)

            train_arr = np.c_[
                input_feature_train_arr, np.array(target_feature_train_df)
            ]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]

            logging.info(f"Saved preprocessing object.")

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )
        except Exception as e:
            raise CustomException(e,sys)
        
if __name__=="__main__":
    from src.components.data_ingestion import DataIngestion

    obj=DataIngestion()
    train_data,test_data=obj.initiate_data_ingestion()
    
    data_transformation=DataTransformation()
    data_transformation.initiate_data_transformation(train_data,test_data)
    
    
    
    