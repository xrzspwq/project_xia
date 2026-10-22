from ucimlrepo import fetch_ucirepo 
import pandas as pd  
# fetch dataset 
predict_students_dropout_and_academic_success = fetch_ucirepo(id=697) 
  
# data (as pandas dataframes) 
df = predict_students_dropout_and_academic_success.data.original

print(df)

# metadata 
#print(predict_students_dropout_and_academic_success.metadata) 
  
# variable information 
#print(predict_students_dropout_and_academic_success.variables) 

#######################################################
# STEP-1: Comprendre les données / Understand the data

