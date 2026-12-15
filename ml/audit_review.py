import pandas as pd

review_csv = r'D:\MedScript_Data\processed\dataset_a\review\label_review_reviewed.csv'
train_csv = r'D:\MedScript_Data\processed\dataset_a\train\train.csv'
val_csv = r'D:\MedScript_Data\processed\dataset_a\validation\validation.csv'
test_csv = r'D:\MedScript_Data\processed\dataset_a\test\test.csv'

df_review = pd.read_csv(review_csv)
df_train = pd.read_csv(train_csv)
df_val = pd.read_csv(val_csv)
df_test = pd.read_csv(test_csv)

train_hashes = set(df_train['image_sha256'])
val_hashes = set(df_val['image_sha256'])
test_hashes = set(df_test['image_sha256'])

def get_split(row):
    sha = row['image_sha256']
    if sha in train_hashes:
        return 'train'
    elif sha in val_hashes:
        return 'val'
    elif sha in test_hashes:
        return 'test'
    return 'none'

df_review['split'] = df_review.apply(get_split, axis=1)

print('Review by split and decision:')
print(df_review.groupby(['split', 'proposed_review_decision']).size().unstack(fill_value=0))

print('\n--- Detailed review rows ---')
for _, row in df_review.iterrows():
    if pd.notna(row['proposed_review_decision']):
        notes = row.get('reviewer_notes', '')
        if pd.isna(notes):
            notes = ''
        print(f"  {row['image_sha256'][:16]}... | {row['split']:5s} | {row['proposed_review_decision']:20s} | {row['medicine_name']} | {notes}")