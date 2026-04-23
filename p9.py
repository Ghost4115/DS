import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
# Load Titanic dataset
titanic = sns.load_dataset('titanic')
# Drop rows where age is null
titanic_clean = titanic.dropna(subset=['age'])
print('Dataset after removing null ages:', titanic_clean.shape)
# Box Plot: Age distribution by Sex and Survival
plt.figure(figsize=(10, 6))
sns.boxplot(x='sex', y='age', hue='survived', data=titanic_clean,
 palette={0:'salmon', 1:'skyblue'})
plt.title('Age Distribution by Gender and Survival Status')
plt.xlabel('Gender'); plt.ylabel('Age')
plt.legend(title='Survived', labels=['No (0)', 'Yes (1)'])
plt.tight_layout()
plt.savefig('titanic_boxplot.png', dpi=100)
plt.show()
print('\n=== Box Plot Statistics ===')
for sex in ['male', 'female']:
 for surv in [0, 1]:
    subset = titanic_clean[
 (titanic_clean['sex']==sex) &
 (titanic_clean['survived']==surv)]['age']
 print(f'{sex} | Survived={surv}: '
 f'Min={subset.min():.1f}, Q1={subset.quantile(.25):.1f}, '
 f'Median={subset.median():.1f}, Q3={subset.quantile(.75):.1f}, '
 f'Max={subset.max():.1f}')