import pickle
import os

filepath = "../run/ihm_mod2/ihm_imputed/TS_Text/TS_48/Atten/Text_48/bioLongformer/1024/moe/['laplace']/joint/[16]/top_[4]/batch/irregular_TS_64/irregular_Text_64/use_pt_text_embeddings/2e-05_2_0_0.0004_1_8_128_1_2_512/"
with open(os.path.join(filepath, 'result.pkl'), 'rb') as f:
    result = pickle.load(f)

print(result)