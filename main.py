import pandas as pd
import re
import time
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import warnings
import lightgbm as lgb

warnings.filterwarnings('ignore')

class HazardClassifier:
    def __init__(self):
        self.PREPROCESSED_PATH = '/content/preprocessed_hazards.csv'
        self.HAZARD_PATTERNS = {
            'biological': r'\b(listeria monocytogenes|e\.?coli|clostridium botulinum|salmonella|microbial|bacterial|vibrio cholera|bacillus cereus|staphylococcus)\b',
            'allergens': r'(?:undeclared|allergen)[:\s-]+(peanut|milk|egg|soy|wheat|tree nut|sesame|fish|shellfish|mustard)',
            'foreign bodies': r'\b(glass|plastic|fragments|rubber|metal|gravel|stone)\b',
            'fraud':r'\b(mislabell?ing|unapproved|unhygienic|insanitary|label error|expiry|fake|counterfeit|misleading)\b',
            'chemical': r'\b(benzoic acid|msg|nitrite|toxin|alkaloids|amine|solvent|tadalafil)\b',
            'other hazard': r'\b(under cook|temperature abuse|HACCP violation)\b',
            'organoleptic aspects': r'\b(spoilage|rancid|foul (odour|smell)|off-taste|off-flavour|strange taste|discoloration|moldy|slimy)\b',
            'food additives and flavourings': r'\b(konjac|colors?\s?E\d{3}|artificial (colors?|flavourings?)|E\d{3}|food dye|tartrazine|preservative)\b',
            'migration': r'primary aromatic amines',
            'packaging defect': r'\b(bottle defect|can (leak|bulge)|cap failure|broken seal|packaging damage|label peeled|punctured)\b'
        }
        self.PRODUCT_PATTERNS = {
            'meat, egg and dairy products': r'\b(beef|chicken|pork|sausage|bacon|ham|egg|milk|cheese|yogurt|dairy)\b',
            'seafood': r'\b(salmon|shrimp|tuna|fish|seafood|crab|lobster|oyster)\b',
            'cereals and bakery products': r'\b(bread|roll|muffin|cookie|cracker|biscuit|pastry|croissant|bagel)\b',
            'prepared dishes and snacks': r'\b(pizza|pasta|lasagna|ravioli|burger|sandwich|wrap|meal kit|deli)\b',
            'nuts, nut products and seeds' : r'\b(almond|peanut|walnut|cashew|pistachio|macadamia|seed|nut mix)\b',
            'fruits and vegetables': r'\b(apple|banana|berry|orange|lettuce|spinach|carrot|vegetable mix|fruit salad)\b',
            'drink': r'\b(juice|soda|water|tea|coffee|wine|beer|whiskey|cocktail|smoothie|alcohol|spirits|liquor|brew|ale|stout|cider)\b',
            'confectionery': r'\b(chocolate|candy|sweet|gum|toffee|fudge|caramel|confection)\b',
            'soups, broths, sauces and condiments': r'\b(sauce|ketchup|mayo|dressing|gravy|marinade|spread|dip)\b',
            'fats and oils': r'\b(oil|butter|margarine|shortening|lard|ghee)\b',
            'ices and desserts': r'\b(ice cream|gelato|sorbet|frozen yogurt|dessert|pudding)\b',
            'food contact materials': r'\b(package|bottle|can|wrapper|container|film)\b',
            'dietetic foods, food supplements, fortified foods': r'\b(organic|gluten-free|vegan|keto|low-fat|fortified)\b',
            'herbs and spices': r'\b(basil|oregano|pepper|cumin|cinnamon|spice mix|herb blend)\b',
            'food additives and flavourings': r'\b(additive|preservative|color|flavor|emulsifier)\b',
            'pet feed': r'\b(pet food|dog food|cat food|animal feed)\b',
            'honey and royal jelly': r'\b(honey|royal jelly)\b',
            'feed materials': r'\b(feed materials)\b',
            'cocoa and cocoa preparations, coffee and tea': r'\b(cocoa|coffee|tea)\b',
            'sugars and syrups': r'\b(sugar|syrup|stevia)\b',
        }
        self.bool_cols = ['contains_bacteria', 'contains_allergen', 'contains_foreign', 'hazard_confidence',
    'has_peanut_salmonella', 'has_dairy_listeria', 'has_meat_ecoli',
    'has_snack_allergens', 'has_salad_nuts', 'has_drink_fragments', 
    'has_konjac', 'mentions_leak']
        self.feature_cols =  ['year', 'month', 'day'] + self.bool_cols
       


    def detect_hazard(self, text: str) -> str:
        if pd.isna(text) or not isinstance(text, str):
          return 'other hazard'
        text = text.lower()
        for hazard_type, pattern in self.HAZARD_PATTERNS.items():
            if re.search(pattern, text):
                return hazard_type
        return ''

    def clean_text(self, text):
        patterns = [
          (r'(?i)case number:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)date (opened|closed):.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)recall class:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)press release:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)domestic est\.? number:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)imported product:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)foreign estab\.? number:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)city:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)state:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)country:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)total pounds recalled:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)pounds recovered:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)distribution:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)company/firm:.*?(?=name:|product:|problem:|$)', ''),
          (r'(?i)extent of.*?distribution:.*?(?=name:|product:|problem:|$)', ''),
          
          # administrative words
          (r'(?i)\b(recall|alert|voluntary|warning|notification|fsis-\d+|class [i]{1,3})\b', ''),
          (r'(?i)\b(from:|reason for|hazard classification|company|firm|distribution)\b', ''),
          (r'(?i)\b(alberta|british columbia|manitoba|ontario|quebec|saskatchewan)\b', ''),
          (r'(?i)\b(retail|contents|details|what|possibly|national)\b', ''),
          
          # Quantities and dates
          (r'\b\d+[kg]b?|\d+oz|pack\s+of\s+\d+', ''),
          (r'\b\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2}', ''),  # Dates
          (r'\b\d{2,}', ''), 
          
          (r'[\n\r\t]+', ' '),
          (r'\s{2,}', ' '),
          (r'[^\w\s]', ' '),  # Remove special characters
          (r'\b[a-z]\b', '') 
          ]
      
        for pattern, repl in patterns:
            text = re.sub(pattern, repl, text)
    
        return text.strip()[:500]

    def fast_feature_engineering(self, df):
        print(f"[{time.time():.2f}] Fast feature engineering...")
        df = df.copy()
        df['text'] = (df['title'] + ' ' + df['text']).apply(self.clean_text).astype(str)
        df['hazard_clean'] = df['text'].apply(self.detect_hazard)
        df['hazard_clean'] = df['hazard_clean'].astype(str)
        
        df['contains_bacteria'] = df['text'].str.contains(r'\b(bacteria|listeria|salmonella)\b', case=False).astype(int)
        df['contains_allergen'] = df['text'].str.contains(r'\b(undeclared|allergen)\b', case=False).astype(int)
        df['contains_foreign'] = df['text'].str.contains(r'\b(glass|metal|plastic)\b', case=False).astype(int)
        df['hazard_confidence'] = df.apply(self._quick_confidence, axis=1)
        df['has_peanut_salmonella'] = df['text'].str.contains(r'\b(peanut|nut)\b', case=False) & df['text'].str.contains(r'\bsalmonella\b', case=False)
        df['has_salad_nuts'] = df['text'].str.contains(r'\bsalad\b', case=False) & df['text'].str.contains(r'\bnut\b', case=False)
        df['has_konjac'] = df['text'].str.contains(r'\bkonjac\b', case=False)
        df['mentions_leak'] = df['text'].str.contains(r'\b(can leak|bottle defect)\b', case=False)
        df['has_dairy_listeria'] = df['text'].str.contains(r'\b(cheese|milk|yogurt|dairy)\b') & df['text'].str.contains(r'\blisteria\b', case=False)
        df['has_meat_ecoli'] = df['text'].str.contains(r'\b(chicken|beef|pork|meat)\b') & df['text'].str.contains(r'\b(e\.?coli)\b')
        df['has_snack_allergens'] = df['text'].str.contains(self.PRODUCT_PATTERNS['prepared dishes and snacks']) & df['contains_allergen']
        df['has_drink_fragments'] = df['text'].str.contains(self.PRODUCT_PATTERNS['drink']) & df['contains_foreign']
    
        for col in self.bool_cols:
            df[col] = df[col].astype(int)

        df = df.replace([np.inf, -np.inf], 0)
        for col in df.columns:
          if df[col].dtype in ['object', 'string']:
              df[col] = df[col].fillna('')
          else:
              df[col] = df[col].fillna(0)

        numeric_cols = ['year', 'month', 'day', 'hazard_confidence']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

        print(f"[{time.time():.2f}] Feature engineering complete")
        return df

    def _quick_confidence(self, row):
        text = row['text'].lower()
        hazard = row['hazard_clean']
        if hazard and hazard in self.HAZARD_PATTERNS:
            if re.search(self.HAZARD_PATTERNS[hazard], text):
                return 1.0
            for keyword, likely_hazard in self.PRODUCT_PATTERNS.items():
                if keyword in text and hazard == likely_hazard:
                    return 0.7
            return 0.3
        return 0.0

    def build_fast_pipeline(self, model, y_train):
        print(f"[{time.time():.2f}] Building pipeline for {type(model).__name__}...")
        min_class_size = y_train.value_counts().min()
        k_neighbors = min(3, max(1, min_class_size - 1))

        preprocessor = ColumnTransformer([
          ('text', TfidfVectorizer(max_features=8000, ngram_range=(1,3), stop_words='english', min_df=2, max_df=0.9), 'text'),
          ('hazard', OneHotEncoder(handle_unknown='ignore'), ['hazard_clean']),
          ('country', OneHotEncoder(handle_unknown='ignore'), ['country']), 
          ('numeric', StandardScaler(), self.feature_cols)
      ])

        return ImbPipeline([
            ('preprocessor', preprocessor),
            ('smote', SMOTE(k_neighbors=k_neighbors, random_state=42)),
            ('classifier', model)
        ])


    def train_fast_models(self, df, target_col, model_name):
        print(f"[{time.time():.2f}] Training fast {model_name} models...")
        df = self.fast_feature_engineering(df)
        class_counts = df[target_col].value_counts()
        valid_classes = class_counts[class_counts >= 10].index
        df = df[df[target_col].isin(valid_classes)].reset_index(drop=True)
        print(f"[{time.time():.2f}] Training on {len(df)} samples, {len(valid_classes)} classes")
        req_cols = ['text','country','hazard_clean', 'year', 'month', 'day', 
        'contains_bacteria', 'contains_allergen', 'contains_foreign', 'hazard_confidence',
        'has_peanut_salmonella', 'has_dairy_listeria', 'has_meat_ecoli',
        'has_snack_allergens', 'has_salad_nuts', 'has_drink_fragments', 
        'has_konjac', 'mentions_leak']
        missing_cols = [col for col in req_cols if col not in df.columns]
        if missing_cols:
            print(f"Missing columns: {missing_cols}")
            print(f"Available columns: {df.columns.tolist()}")
            return {}
        
        X = df[req_cols]
        y = df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

        models = {
            'ridge': RidgeClassifier(class_weight='balanced'), #ridge - Macro F1: 0.7760, Weighted F1: 0.9117 in 7.89secs
            'lightgbm': lgb.LGBMClassifier( #lightgbm - Macro F1: 0.7569, Weighted F1: 0.9119
              objective='multiclass',
              num_class=len(valid_classes),
              boosting_type='gbdt',
              num_leaves=63,
              learning_rate=0.03,
              n_estimators=500,
              max_depth=12,
              min_child_samples=5,
              feature_fraction=0.8,
              bagging_fraction=0.7,
              bagging_freq=5,
              reg_alpha=1.0,
              reg_lambda=1.0,
              class_weight='balanced',
              importance_type='gain',
              verbose=-1,
              random_state=42
          ),
            'logistic': LogisticRegression(class_weight='balanced', max_iter=500, C=1.0, random_state=42), #Macro F1: 0.7234, Weighted F1: 0.8949
        }

        best_score = 0
        best_model = None
        results = {}

        for name, model in models.items():
            try:
                print(f"[{time.time():.2f}] Training {name}...")
                pipeline = self.build_fast_pipeline(model, y_train)

                start = time.time()
                pipeline.fit(X_train, y_train)
                print(f"Trained {name} in {time.time() - start:.2f}s")
                y_pred = pipeline.predict(X_test)

                macro_f1 = f1_score(y_test, y_pred, average='macro')
                weighted_f1 = f1_score(y_test, y_pred, average='weighted')

                results[name] = {
                    'macro_f1': macro_f1,
                    'weighted_f1': weighted_f1,
                    'pipeline': pipeline
                }

                print(f"[{time.time():.2f}] {name} - Macro F1: {macro_f1:.4f}, Weighted F1: {weighted_f1:.4f}")
                model_filename = f'{name}_{model_name}_model.joblib'
                joblib.dump(pipeline, model_filename)
                print(f"[{time.time():.2f}] Saved {name} model as: {model_filename}")

                if macro_f1 > best_score:
                    best_score = macro_f1
                    best_model = pipeline
                    best_name = name

            except Exception as e:
                print(f"[{time.time():.2f}] Error with {name}: {str(e)}")

        if best_model:
            print(f"\n[{time.time():.2f}] Best model: {best_name} (Macro F1: {best_score:.4f})")
            final_pred = best_model.predict(X_test)
            print("\nClassification Report:")
            print(classification_report(y_test, final_pred))

        return results

    def train_evaluate(self, df_path):
        print(f"[{time.time():.2f}] Starting fast hazard classification...")

        if os.path.exists(self.PREPROCESSED_PATH):
            df = pd.read_csv(self.PREPROCESSED_PATH, low_memory=False)
            print(f"[{time.time():.2f}] Loaded {len(df)} samples from preprocessed path")
        elif os.path.exists(df_path):
            df = pd.read_csv(df_path, low_memory=False)
            df = self.fast_feature_engineering(df)
            df.to_csv(self.PREPROCESSED_PATH, index=False)
            print(f"[{time.time():.2f}] Preprocessed and saved to {self.PREPROCESSED_PATH}")
        else:
            print("No valid dataset found.")
            return

        results = self.train_fast_models(df, 'hazard-type', 'hazard')

        print(f"\n[{time.time():.2f}] Training Summary:")
        for model_name, result in results.items():
            if 'macro_f1' in result:
                print(f"{model_name}: {result['macro_f1']:.4f}")
def generate_predictions(test_file_path):
    test_df = pd.read_csv(test_file_path)
    print(f"Loaded {len(test_df)} test cases")
    
    preprocessor = HazardClassifier()
    processed_test = preprocessor.fast_feature_engineering(test_df)
    
    feature_cols = [
        'text', 'hazard_clean', 'year', 'month', 'day', 'country',
        'contains_bacteria', 'contains_allergen', 'contains_foreign', 'hazard_confidence',
        'has_peanut_salmonella', 'has_dairy_listeria', 'has_meat_ecoli',
        'has_snack_allergens', 'has_salad_nuts', 'has_drink_fragments', 
        'has_konjac', 'mentions_leak'
    ]
    
    X_test = processed_test[feature_cols]
    models = {
        'ridge': 'ridge_hazard_model.joblib', 
        'logistic': 'logistic_hazard_model.joblib',
        'lightgbm': 'lightgbm_hazard_model.joblib',
    }
    
    predictions = {}
    
    for model_name, model_file in models.items():
        try:
            model = joblib.load(model_file)
            
            y_pred = model.predict(X_test)
            
            results_df = pd.DataFrame({
                'ID': processed_test['ID'],
                'hazard': y_pred
            })
            
            output_file = f'{model_name}_predictions.csv'
            results_df.to_csv(output_file, index=False)
            
            predictions[model_name] = results_df
            print(f"✅ {model_name} predictions saved to {output_file}")
            
        except FileNotFoundError:
            print(f"❌ Model file {model_file} not found for {model_name}")
            
            fallback_pred = processed_test['hazard_clean'].values
            results_df = pd.DataFrame({
                'ID': processed_test['ID'],
                'hazard': fallback_pred
            })
            
            output_file = f'{model_name}_predictions_fallback.csv'
            results_df.to_csv(output_file, index=False)
            predictions[model_name] = results_df
            print(f"✅ {model_name} fallback predictions saved to {output_file}")
    
    combined_results = pd.DataFrame({'ID': processed_test['ID']})
    
    for model_name, pred_df in predictions.items():
        combined_results[f'{model_name}_prediction'] = pred_df['hazard']
    
    combined_results['text_snippet'] = processed_test['text'].str[:100]
    
    combined_results.to_csv('all_model_predictions.csv', index=False)
    print("✅ Combined predictions saved to all_model_predictions.csv")
    
    return predictions

if __name__ == "__main__":
    print(f"[{time.time():.2f}] Starting fast training...")
    classifier = HazardClassifier()
    classifier.train_evaluate("/content/Hazards_LABELLED_TRAIN.csv")
    print(f"[{time.time():.2f}] Training complete!")
    predictions = generate_predictions('/content/Hazards_UNLABELLED_TEST.csv')
    
    print("\nSample Predictions:")
    for model_name, pred_df in predictions.items():
        print(f"\n{model_name.upper()} Model:")
        print(pred_df.head())
