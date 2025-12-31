import pandas as pd
import matplotlib.pyplot as plt

# Modelin en çok güvendiği özellikleri gör
if hasattr(best_model, 'feature_importances_'):
    # Sütun isimlerini al (Önceki aşamada belirlediğimiz listelerden)
    feature_names = numerical_columns + list(preprocessing_obj.transformers_[1][1].get_feature_names_out())
    
    feature_imp = pd.Series(best_model.feature_importances_, index=feature_names).sort_values(ascending=False)
    
    print("\n--- Özellik Önem Sıralaması ---")
    print(feature_imp.head(10))