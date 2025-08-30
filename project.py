

import dash
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output, State
import plotly.express as px
import pandas as pd
import praw
import config
from transformers import pipeline


print("Initializing Dash app...")
app = dash.Dash(__name__)

print("Loading sentiment analysis model... (This might take a moment)")
sentiment_pipeline = pipeline("sentiment-analysis")

print("Connecting to Reddit...")
reddit = praw.Reddit(
    client_id=config.REDDIT_CLIENT_ID,
    client_secret=config.REDDIT_CLIENT_SECRET,
    user_agent=config.REDDIT_USER_AGENT,
)
print("Initialization complete. App is ready.")


app.layout = html.Div([
    html.H1("Reddit Sentiment Analyzer", style={'textAlign': 'center'}),
    
    html.Div([
        dcc.Input(id='subreddit-input', type='text', placeholder='Enter subreddit (e.g., technology)', style={'marginRight':'10px'}),
        dcc.Input(id='keyword-input', type='text', placeholder='Enter keyword (e.g., Apple)', style={'marginRight':'10px'}),
        dcc.Input(id='limit-input', type='number', placeholder='Number of posts (e.g., 25)', style={'marginRight':'10px'}),
        html.Button('Analyze Sentiment', id='submit-button', n_clicks=0)
    ], style={'textAlign': 'center', 'padding': '20px'}),
    
    html.Hr(),
    
    
    dcc.Loading(
        id="loading-spinner",
        type="circle",
        children=html.Div(id='results-output')
    )
])


@app.callback(
    Output('results-output', 'children'),
    Input('submit-button', 'n_clicks'),
    [State('subreddit-input', 'value'),
     State('keyword-input', 'value'),
     State('limit-input', 'value')]
)
def update_output(n_clicks, subreddit_name, keyword, post_limit):
    # This function runs every time the 'Analyze Sentiment' button is clicked
    if n_clicks == 0:
        return html.Div("Enter a topic and click 'Analyze' to see the results.")
    if not all([subreddit_name, keyword, post_limit]):
        return html.Div("Please fill in all fields before analyzing.")

    
    results = []
    try:
        subreddit = reddit.subreddit(subreddit_name)
        for submission in subreddit.search(keyword, limit=post_limit):
            title = submission.title
            result = sentiment_pipeline(title)[0]
            label = result['label']
            results.append({'title': title, 'sentiment': label})
    except Exception as e:
        return html.Div(f"An error occurred: {e}")

    if not results:
        return html.Div(f"Could not find any posts with the keyword '{keyword}' in r/{subreddit_name}.")

    
    df = pd.DataFrame(results)
    sentiment_counts = df["sentiment"].value_counts()
    fig = px.bar(
        sentiment_counts, x=sentiment_counts.index, y=sentiment_counts.values,
        labels={'x': 'Sentiment', 'y': 'Number of Posts'},
        title=f"Sentiment for '{keyword}' in r/{subreddit_name}",
        color=sentiment_counts.index,
        color_discrete_map={'POSITIVE': 'green', 'NEGATIVE': 'red'}
    )
    
    return html.Div([
        html.H3("Analysis Graph"),
        dcc.Graph(figure=fig),
        html.H3("Analyzed Posts"),
        dash_table.DataTable(
            data=df.to_dict('records'),
            columns=[{'name': i, 'id': i} for i in df.columns],
            style_cell={'textAlign': 'left', 'whiteSpace': 'normal', 'height': 'auto'},
            page_size=10
        )
    ])


if __name__ == '__main__':
   
    app.run(debug=True)