from flask import Flask, render_template
app1 = Flask(__name__)
@app1.route('/')
def home():
    return 'This is my first Flask route'
@app1.route('/hello/<name>')
def greet(name):
    return f'<h1> Hello {name}! <h1>'
