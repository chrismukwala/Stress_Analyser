from flask import Flask, render_template, request
from stress_analyzer import analyze_poem

app = Flask(__name__)


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', result=None, poem_text='')


@app.route('/analyze', methods=['POST'])
def analyze():
    poem_text = request.form.get('poem', '')
    result = analyze_poem(poem_text)
    return render_template('index.html', result=result, poem_text=poem_text)


if __name__ == '__main__':
    app.run(debug=True, port=5000)
