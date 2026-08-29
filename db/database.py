import os
from dotenv import load_dotenv
from pymongo import MongoClient
import gridfs


# Load environment variables from the .env file
load_dotenv() 

# Get the MongoDB connection settings
MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB")

# Connect to MongoDB
client = MongoClient(MONGO_URI)

# Select the application database
db = client[MONGO_DB]

# Collection used to store image analysis results
analyses_collection = db["analyses"]

# GridFS used to store uploaded image files
fs = gridfs.GridFS(db)