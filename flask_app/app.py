# app.py

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend before importing pyplot

from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS
import io
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import mlflow
import numpy as np
import joblib
import re
import pandas as pd
import pickle
import os
import datetime
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from mlflow.tracking import MlflowClient
import matplotlib.dates as mdates
from youtube_comment_downloader import YoutubeCommentDownloader
import itertools

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Define the preprocessing function
def preprocess_comment(comment):
    """Apply preprocessing transformations to a comment."""
    try:
        # Convert to lowercase
        comment = comment.lower()

        # Remove trailing and leading whitespaces
        comment = comment.strip()

        # Remove newline characters
        comment = re.sub(r'\n', ' ', comment)

        # Remove non-alphanumeric characters, except punctuation
        comment = re.sub(r'[^A-Za-z0-9\s!?.,]', '', comment)

        # Remove stopwords but retain important ones for sentiment analysis
        stop_words = set(stopwords.words('english')) - {'not', 'but', 'however', 'no', 'yet'}
        comment = ' '.join([word for word in comment.split() if word not in stop_words])

        # Lemmatize the words
        lemmatizer = WordNetLemmatizer()
        comment = ' '.join([lemmatizer.lemmatize(word) for word in comment.split()])

        return comment
    except Exception as e:
        print(f"Error in preprocessing comment: {e}")
        return comment

# Load the model and vectorizer from the model registry and local storage
def load_model_and_vectorizer(model_path, vectorizer_path):
    # Try local loading fallback
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        with open(vectorizer_path, 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except Exception as e:
        print(f"Error loading local model and vectorizer: {e}")
        # Trying MLFlow
        try:
            mlflow.set_tracking_uri("http://ec2-54-196-109-131.compute-1.amazonaws.com:5000/")
            client = MlflowClient()
            model_uri = f"models:/my_model/1"
            model = mlflow.pyfunc.load_model(model_uri)
            vectorizer = joblib.load(vectorizer_path)
            return model, vectorizer
        except Exception as e2:
            print(f"MLflow error: {e2}")
            return None, None

model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lgbm_model.pkl")
vectorizer_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tfidf_vectorizer.pkl")

# Initialize the model and vectorizer
model, vectorizer = load_model_and_vectorizer(model_path, vectorizer_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_with_timestamps', methods=['POST'])
def predict_with_timestamps():
    data = request.json
    comments_data = data.get('comments')
    
    if not comments_data:
        return jsonify({"error": "No comments provided"}), 400

    try:
        comments = [item['text'] for item in comments_data]
        timestamps = [item['timestamp'] for item in comments_data]

        # Preprocess each comment before vectorizing
        preprocessed_comments = [preprocess_comment(comment) for comment in comments]
        
        # Transform comments using the vectorizer
        transformed_comments = vectorizer.transform(preprocessed_comments)
        
        # Make predictions
        predictions = model.predict(transformed_comments).tolist()  # Convert to list
        
        # Convert predictions to strings for consistency
        predictions = [str(pred) for pred in predictions]
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500
    
    # Return the response with original comments, predicted sentiments, and timestamps
    response = [{"comment": comment, "sentiment": sentiment, "timestamp": timestamp} for comment, sentiment, timestamp in zip(comments, predictions, timestamps)]
    return jsonify(response)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    comments = data.get('comments')
    
    if not comments:
        return jsonify({"error": "No comments provided"}), 400

    try:
        # Preprocess each comment before vectorizing
        preprocessed_comments = [preprocess_comment(comment) for comment in comments]
        
        # Transform comments using the vectorizer
        transformed_comments = vectorizer.transform(preprocessed_comments)
        
        # Make predictions
        predictions = model.predict(transformed_comments).tolist()  # Convert to list
        
        # Convert predictions to strings for consistency
        predictions = [str(pred) for pred in predictions]
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500
    
    # Return the response with original comments and predicted sentiments
    response = [{"comment": comment, "sentiment": sentiment} for comment, sentiment in zip(comments, predictions)]
    return jsonify(response)

@app.route('/generate_chart', methods=['POST'])
def generate_chart():
    try:
        data = request.get_json()
        sentiment_counts = data.get('sentiment_counts')
        
        if not sentiment_counts:
            return jsonify({"error": "No sentiment counts provided"}), 400

        # Prepare data for the pie chart
        labels = ['Positive', 'Neutral', 'Negative']
        sizes = [
            int(sentiment_counts.get('1', 0)),
            int(sentiment_counts.get('0', 0)),
            int(sentiment_counts.get('-1', 0))
        ]
        if sum(sizes) == 0:
            raise ValueError("Sentiment counts sum to zero")
        
        colors = ['#4CAF50', '#9E9E9E', '#FF5252']  # Green, Gray, Red

        # Generate the pie chart with higher resolution
        fig, ax = plt.subplots(figsize=(7, 7), dpi=300)
        # Ensure transparency
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)

        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=140,
            textprops={'color': '#2c3e50', 'fontsize': 15, 'fontweight': 'bold'},
            wedgeprops={'linewidth': 2.5, 'edgecolor': 'white'},
            pctdistance=0.8
        )
        
        # Make the pie chart look like a modern donut chart for better aesthetic
        centre_circle = plt.Circle((0,0),0.55,fc='white')
        fig.gca().add_artist(centre_circle)
        
        ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.

        # Save the chart to a BytesIO object in high-res
        img_io = io.BytesIO()
        fig.savefig(img_io, format='PNG', transparent=True, bbox_inches='tight', pad_inches=0.1)
        img_io.seek(0)
        plt.close(fig)

        # Return the image as a response
        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_chart: {e}")
        return jsonify({"error": f"Chart generation failed: {str(e)}"}), 500

@app.route('/generate_wordcloud', methods=['POST'])
def generate_wordcloud():
    try:
        data = request.get_json()
        comments = data.get('comments')

        if not comments:
            return jsonify({"error": "No comments provided"}), 400

        # Preprocess comments
        preprocessed_comments = [preprocess_comment(comment) for comment in comments]

        # Combine all comments into a single string
        text = ' '.join(preprocessed_comments)

        # Generate the word cloud with higher resolution
        wordcloud = WordCloud(
            width=1200,
            height=600,
            background_color='rgba(255, 255, 255, 0)', mode='RGBA',
            colormap='GnBu', # Cleaner, more professional analytical colormap
            stopwords=set(stopwords.words('english')),
            max_words=100,
            contour_width=0,
            min_font_size=12,
            font_step=2,
            collocations=False
        ).generate(text)

        # Save the word cloud to a BytesIO object
        img_io = io.BytesIO()
        wordcloud.to_image().save(img_io, format='PNG')
        img_io.seek(0)

        # Return the image as a response
        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_wordcloud: {e}")
        return jsonify({"error": f"Word cloud generation failed: {str(e)}"}), 500

@app.route('/generate_trend_graph', methods=['POST'])
def generate_trend_graph():
    try:
        data = request.get_json()
        sentiment_data = data.get('sentiment_data')

        if not sentiment_data:
            return jsonify({"error": "No sentiment data provided"}), 400

        # Convert sentiment_data to DataFrame
        df = pd.DataFrame(sentiment_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Set the timestamp as the index
        df.set_index('timestamp', inplace=True)

        # Ensure the 'sentiment' column is numeric
        df['sentiment'] = df['sentiment'].astype(int)

        # Map sentiment values to labels
        sentiment_labels = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}

        # Calculate the time range of comments
        time_range = df.index.max() - df.index.min()
        
        # If the time range is 0 (meaning all comments were assigned the same timestamp because 
        # timeParsed was missing from the scraper), we must pivot to a Distribution Bar Chart
        if time_range.total_seconds() == 0:
            # Calculate overall percentages
            total_comments = len(df)
            sentiment_counts = df['sentiment'].value_counts()
            percentages = (sentiment_counts / total_comments) * 100
            
            # Ensure all sentiments exist
            for s in [-1, 0, 1]:
                if s not in percentages:
                    percentages[s] = 0.0

            # Prepare High-Res Distribution Bar Chart
            fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
            fig.patch.set_alpha(0.0)
            ax.patch.set_alpha(0.0)

            colors = ['#FF5252', '#9E9E9E', '#4CAF50']  # Red, Gray, Green
            labels = ['Negative', 'Neutral', 'Positive']
            values = [percentages[-1], percentages[0], percentages[1]]

            # Slightly thicker, rounded-feeling horizontal bars
            bars = ax.barh(labels, values, color=colors, height=0.5, edgecolor='none')

            # Add crisp data labels
            for bar in bars:
                width = bar.get_width()
                ax.text(width + 2, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', 
                        ha='left', va='center', color='#2c3e50', fontweight='bold', fontsize=13)

            ax.set_title('Overall Sentiment Distribution', color='#2c3e50', fontsize=20, fontweight='900', pad=25)
            ax.set_xlabel('Percentage of Comments (%)', color='#7f8c8d', fontsize=14, fontweight='bold', labelpad=15)
            ax.set_xlim(0, max(values) + 20) # Add comfortable padding for labels
            
            # Clean up grid and axes for modern look
            ax.grid(True, axis='x', color='#e0e6ed', linestyle='-', alpha=0.5, linewidth=1.5)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_color('#bdc3c7')
            ax.spines['bottom'].set_linewidth(1.5)
            ax.spines['left'].set_visible(False) # Hide the left Y-axis spine for cleaner bars
            ax.tick_params(axis='y', colors='#34495e', labelsize=14, fontweight='bold', length=0) # Remove y-axis ticks
            ax.tick_params(axis='x', colors='#7f8c8d', labelsize=12, pad=10)

            fig.tight_layout()

        else:
            # Decide on the resampling frequency based on the time range
            if time_range.total_seconds() <= 3600:
                freq = '5min'  # 5 minute intervals for up to an hour
                date_format = '%H:%M'
            elif time_range.days <= 1:
                freq = 'h'      # Hourly intervals for up to a day
                date_format = '%H:%M'
            elif time_range.days <= 7:
                freq = '6h'     # 6-hour intervals for up to a week
                date_format = '%b %d %H:%M'
            elif time_range.days <= 30:
                freq = 'D'      # Daily intervals for up to a month
                date_format = '%b %d'
            else:
                freq = 'W'      # Weekly intervals for more than a month
                date_format = '%Y-%m-%d'

            # Resample the data
            resampled_counts = df.resample(freq)['sentiment'].value_counts().unstack(fill_value=0)

            # Calculate total counts per interval
            interval_totals = resampled_counts.sum(axis=1)

            # Calculate percentages
            resampled_percentages = (resampled_counts.T / interval_totals).T * 100
            resampled_percentages = resampled_percentages.fillna(0)

            # Ensure all sentiment columns are present
            for sentiment_value in [-1, 0, 1]:
                if sentiment_value not in resampled_percentages.columns:
                    resampled_percentages[sentiment_value] = 0

            # Sort columns by sentiment value
            resampled_percentages = resampled_percentages[[-1, 0, 1]]

            # Plotting High Res Timeline Trend Graph
            fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
            # Ensure setting background to transparent for integration in UI
            fig.patch.set_alpha(0.0)
            ax.patch.set_alpha(0.0)

            colors = {
                -1: '#FF5252',     # Negative sentiment (Red)
                0: '#9E9E9E',     # Neutral sentiment (Gray)
                1: '#4CAF50'      # Positive sentiment (Green)
            }

            for sentiment_value in [-1, 0, 1]:
                ax.plot(
                    resampled_percentages.index,
                    resampled_percentages[sentiment_value],
                    marker='o',
                    linestyle='-',
                    linewidth=3, # Thicker lines
                    markersize=8, # Larger plot points
                    # markerfacecolor='white', # Add hollow circle look for aesthetic
                    # markeredgewidth=2,
                    label=sentiment_labels[sentiment_value],
                    color=colors[sentiment_value]
                )

            ax.set_title('Sentiment Trend Analysis', color='#2c3e50', fontsize=20, fontweight='900', pad=25)
            ax.set_xlabel('Time', color='#7f8c8d', fontsize=14, fontweight='bold', labelpad=15)
            ax.set_ylabel('Percentage of Comments (%)', color='#7f8c8d', fontsize=14, fontweight='bold', labelpad=15)
            
            # Clean up grid and axes
            ax.grid(True, color='#e0e6ed', linestyle='-', alpha=0.6, linewidth=1.5)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_color('#bdc3c7')
            ax.spines['bottom'].set_linewidth(1.5)
            ax.spines['left'].set_color('#bdc3c7')
            ax.spines['left'].set_linewidth(1.5)
            ax.tick_params(axis='x', colors='#34495e', rotation=45, labelsize=12)
            ax.tick_params(axis='y', colors='#34495e', labelsize=12)

            # Format the x-axis dates
            ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())

            # Add a sleek legend outside the plot area
            legend = ax.legend(facecolor='#ffffff', edgecolor='#e0e6ed', labelcolor='#2c3e50', 
                               framealpha=0.95, loc='upper center', bbox_to_anchor=(0.5, -0.2), 
                               ncol=3, fontsize=12, shadow=True)

            # Adjust layout to fit the legend at the bottom
            fig.tight_layout()
            plt.subplots_adjust(bottom=0.25)

        # Save the graph to a BytesIO object in high-res
        img_io = io.BytesIO()
        fig.savefig(img_io, format='PNG', transparent=True, bbox_inches='tight', pad_inches=0.1)
        img_io.seek(0)
        plt.close(fig)

        # Return the image as a response
        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_trend_graph: {e}")
        return jsonify({"error": f"Trend graph generation failed: {str(e)}"}), 500

@app.route('/analyze_url', methods=['POST'])
def analyze_url():
    data = request.json
    url = data.get('url')
    
    if not url:
        return jsonify({"error": "No URL provided"}), 400

    try:
        downloader = YoutubeCommentDownloader()
        # Fetch up to 100 comments to avoid long waiting times
        comments_generator = downloader.get_comments_from_url(url, sort_by=0)
        comments_data = list(itertools.islice(comments_generator, 100))
        
        if not comments_data:
            return jsonify({"error": "No comments found on this video"}), 404

        comments = [item['text'] for item in comments_data]
        
        timestamps = []
        for item in comments_data:
            if 'timeParsed' in item and item['timeParsed']:
                try:
                    dt = datetime.datetime.fromtimestamp(item['timeParsed']).isoformat()
                except:
                    dt = datetime.datetime.now().isoformat()
            else:
                dt = datetime.datetime.now().isoformat()
            timestamps.append(dt)

        # Preprocess each comment before vectorizing
        preprocessed_comments = [preprocess_comment(comment) for comment in comments]
        
        # Transform comments using the vectorizer
        transformed_comments = vectorizer.transform(preprocessed_comments)
        
        # Make predictions
        predictions = model.predict(transformed_comments).tolist()
        predictions = [str(pred) for pred in predictions]
        
        # Aggregate sentiment counts
        sentiment_counts = {"1": 0, "0": 0, "-1": 0}
        for p in predictions:
            if p in sentiment_counts:
                sentiment_counts[p] += 1
                
        # Return response with aggregated stats and individual comments
        response = {
            "sentiment_counts": sentiment_counts,
            "comments": [{"comment": c, "sentiment": s, "timestamp": str(t)} for c, s, t in zip(comments, predictions, timestamps)]
        }
        return jsonify(response)
    except Exception as e:
        app.logger.error(f"Error in /analyze_url: {e}")
        return jsonify({"error": f"Failed to analyze URL: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
