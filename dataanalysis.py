import pandas
import matplotlib.pyplot as plt
from gensim.parsing.preprocessing import remove_stopwords

df = pandas.read_csv('patent_drawing.csv')
print(df.info())
df = df.convert_dtypes(infer_objects=True)
#converted datatype of all columns to strings
print(df.info()) 
print(df.describe())
#removed spaces
overall_series = df.text.str.split(" ")
#transformed into a single column of single strings
overall_series = overall_series.explode().convert_dtypes()
overall_df = overall_series.to_frame()
#filtered only words
overall_df = overall_df.query('text.str.isalpha()')
print(overall_df.info())
print(overall_df.describe())
print(overall_df.head(40))
#grouped by word
grouped = overall_df.groupby('text')

#top ten most common terms over all patents
print(grouped.size().sort_values(ascending=False).head(10))

#create a visualization comparing frequencies of the 10 most common terms between the two patent types
patents = df[['patent_id', 'text']]
utility = patents.query('patent_id.str.isnumeric()')
design = patents.query('~patent_id.str.isnumeric()')

utility_series = utility.text.str.split(" ")
utility_series = utility_series.explode().convert_dtypes()
utility_df = utility_series.to_frame()
utility_df = utility_df.query('text.str.isalpha()')
grouped_utility = utility_df.groupby('text')

design_series = design.text.str.split(" ")
design_series = design_series.explode().convert_dtypes()
design_df = design_series.to_frame()
design_df = design_df.query('text.str.isalpha()')
grouped_design = design_df.groupby('text')

print(grouped_utility.size().sort_values(ascending=False).head(10))
print(grouped_design.size().sort_values(ascending=False).head(10))

udf = grouped_utility.size().sort_values(ascending=False).head(10).to_frame()
ddf = grouped_design.size().sort_values(ascending=False).head(10).to_frame()

utility_axes=udf.plot.bar(title = 'Utility Patent Descriptions Top 10 Most Common Terms', legend=False, ylabel= 'Frequency')
design_axes=ddf.plot.bar(color='green', title='Design Patent Descriptions Top 10 Most Common Terms', legend=False, ylabel= 'Frequency')
utility_axes.plot()
design_axes.plot()
plt.show()

#removing stop words
utility_df_without_stop_words = utility_df['text'].apply(remove_stopwords).to_frame()
design_df_without_stop_words = design_df['text'].apply(remove_stopwords).to_frame()
grouped_utility_without_stop_words = utility_df_without_stop_words.groupby('text')
grouped_design_without_stop_words = design_df_without_stop_words.groupby('text')
uwostopdf = grouped_utility_without_stop_words.size().sort_values(ascending=False).head(10).to_frame()[1:]
dwotopdf = grouped_design_without_stop_words.size().sort_values(ascending=False).head(10).to_frame()[1:]
#plotting new bar graphs
utility_without_stop_axes = uwostopdf.plot.bar(title = 'Utility Patent Descriptions Without Stop Words\n Top 10 Most Common Terms', color='cyan', legend=False, ylabel= 'Frequency')
design_without_stop_axes = dwotopdf.plot.bar(title = 'Design Patent Descriptions Without Stop Words\n Top 10 Most Common Terms', color='#B5E61D', legend=False, ylabel= 'Frequency')
utility_without_stop_axes.plot()
design_without_stop_axes.plot()
plt.show()

# My approach for this problem was to make use of the pandas query() function for filtering restrictly words from the text descriptions as
# well as distingushing between patent types. I decided to go with a NLP library called gensim for filtering 'stop words'. The word 'view'
# seems to be a standout case after filtering 'stop words' with a drastic peak above the remaining near uniform terms in both patent types.