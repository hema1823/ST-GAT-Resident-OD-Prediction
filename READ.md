#  Always stay in the project root folder
# step 1 - create virtual environment 
python -m venv mobile_venv (****if not created*)

# step 2 - activate environment
mobile_venv\Scripts\activate

# step 3 - install requiremts
pip install -r requirements.txt

# step 4 - create database in mysql command line client 
create database urban_od_db;

# step 5 - make migrations
python manage.py makemigrations
python manage.py migrate

-----------------ALREADY EXITS--------------------------

# Step 6 — Generate dataset
python generate_dataset.py

# Step 7 — DTW cleaning
python ml_pipeline/dtw_cleaner.py

# Step 8 — Build graph
python ml_pipeline/graph_builder.py

# Step 9 — Train model
python ml_pipeline/train_stgat.py

# Step 10 — Evaluate (optional, shows MSE/MAE/RMSE)
python ml_pipeline/evaluate_model.py

---------------------------------------------------



-----CONTINUE FROM HERE-------

# step 11 - createsuperuser
python manage.py createsuperuser

# Step 12 — Run Django server
python manage.py runserver
