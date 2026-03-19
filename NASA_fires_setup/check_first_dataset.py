import pandas as pd

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

df = pd.read_csv('fires_proceed_data/fire_dataset_archive_2001_2025.csv', nrows=10)
print("ПЕРВЫЕ 10 СТРОК")
print(df.to_string())

df = pd.read_csv('fires_proceed_data/fire_dataset_archive_2001_2025.csv')

fires = df[df['fire_occurred'] == 1].head(100)
print("="*70)
print("100 СТРОК С ПОЖАРАМИ")
print(fires.to_string())