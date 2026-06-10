# Student Marks Prediction using Linear Regression
# Simple script: loads CSV, trains model, predicts marks from study hours

import sys
import pandas as pd
from sklearn.linear_model import LinearRegression


def load_data(path='student_marks.csv'):
    """Load dataset from CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def train_model(df):
    """Train and return a Linear Regression model."""
    X = df[['Hours']].values
    y = df['Marks'].values
    model = LinearRegression()
    model.fit(X, y)
    return model


def parse_hours_input(input_str):
    """Parse a string containing one or more hours values.

    Accepts comma- or whitespace-separated numbers and returns a list of floats.
    """
    parts = [p.strip() for p in input_str.replace(',', ' ').split() if p.strip()]
    hours_list = []
    for p in parts:
        try:
            h = float(p)
            if h < 0:
                raise ValueError('Hours cannot be negative')
            hours_list.append(h)
        except ValueError:
            # skip invalid tokens
            continue
    return hours_list


def get_hours_from_input():
    """Prompt user for study hours and return a list of floats. Handles invalid input."""
    hours_str = input('Enter study hours (comma-separated for multiple values): ').strip()
    hours_list = parse_hours_input(hours_str)
    if not hours_list:
        print('Invalid input: please provide one or more non-negative numbers.')
        return None
    return hours_list


def main():
    # Load dataset
    try:
        df = load_data()
    except FileNotFoundError:
        print('Dataset file "student_marks.csv" not found in the script directory.')
        sys.exit(1)

    # Train model
    model = train_model(df)

    # If hours are provided as CLI args, use them; otherwise prompt the user.
    hours_values = []
    if len(sys.argv) > 1:
        # parse command-line args as floats, ignore invalid
        for arg in sys.argv[1:]:
            try:
                h = float(arg)
                if h < 0:
                    raise ValueError
                hours_values.append(h)
            except ValueError:
                print(f'Warning: ignoring invalid CLI value: {arg}')
    else:
        hours_values = get_hours_from_input() or []

    if not hours_values:
        sys.exit(1)

    # Predict and display results for each input
    for h in hours_values:
        predicted = model.predict([[h]])[0]
        print(f'Hours: {h} -> Predicted Marks: {predicted:.2f}')


if __name__ == '__main__':
    main()
