# YouTube Comment Insight Engine

An AI-powered system that analyzes the sentiment of YouTube comments to extract meaningful insights about audience reactions. This project allows users to input a YouTube video link, automatically fetch comments, and perform sentiment analysis using machine learning and natural language processing techniques. The system classifies comments into Positive, Neutral, and Negative sentiments and visualizes the results through analytical charts and word clouds.

📌 Features

• Comment Extraction: Fetches comments directly from a YouTube video using its URL.

• Sentiment Analysis: Uses machine learning and NLP techniques to classify comments into Positive, Neutral, or Negative sentiments.

• Visualization: Generates sentiment distribution charts for quick analysis.

• Word Cloud Generation: Highlights frequently used words in the comment section.

• Experiment Tracking: Integrates MLflow Tracking to monitor model performance and manage machine learning experiments.

• Containerized Deployment: Uses Docker to ensure reproducible and consistent execution across different environments.

🖥️ How to Use

1. Provide Video URL: Enter the YouTube video link in the system.

2. Fetch Comments: The system extracts comments from the video.

3. Sentiment Analysis: Comments are processed through a sentiment analysis pipeline.

4. Visual Insights: View sentiment distribution charts and word cloud results.

5. Analyze Audience Reaction: Understand overall viewer sentiment and trends.

🔑 Key Components

• Data Extraction: Collects comments from YouTube videos.

• Sentiment Classification: Processes comments using a machine learning model.

• MLflow Tracking: Tracks experiments, parameters, and model performance.

• Visualization Module: Generates charts and word cloud for insight generation.

• Docker Environment: Ensures consistent runtime and deployment.

⚙ Requirements

• Python 3.x

• Docker

• MLflow

• Required Python libraries listed in requirements.txt

▶ How to Run with Docker

1. Pull the Docker image:

docker pull basit633534/youtube-analysis

2. Run the container:

docker run -p 5000:5000 basit633534/youtube-analysis

🚀 Project Impact

This project demonstrates the development of an end-to-end machine learning application that integrates sentiment analysis, experiment tracking with MLflow, and containerized deployment using Docker to analyze real-world social media data efficiently.
