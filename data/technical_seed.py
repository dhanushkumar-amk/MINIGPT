"""Project-authored concise technical facts and questions, grouped by source page.

These are small synthetic teaching examples, not a claimed expert-curated benchmark.
Each tuple is (question, answer). Source URLs identify primary factual references.
"""
SECTIONS = [
('python_functions','https://docs.python.org/3.11/library/functions.html',[
('What does len return?','The number of items in an object.'),
('Which function converts a string to an integer?','Use int() to convert a numeric string to an integer.'),
('Which function opens a file?','Use open() to open a file.')]),
('python_json','https://docs.python.org/3.11/library/json.html',[
('How do I parse a JSON string in Python?','Use json.loads() to parse a JSON string.'),
('How do I turn a Python object into a JSON string?','Use json.dumps() to create a JSON string.'),
('What error can invalid JSON raise?','Invalid JSON can raise json.JSONDecodeError.')]),
('python_csv','https://docs.python.org/3.11/library/csv.html',[
('Which Python module reads CSV files?','Use the csv module to read CSV files.'),
('Which CSV reader returns dictionaries?','csv.DictReader returns each row as a dictionary.'),
('How should a file be opened for csv on Python?','Open the file with newline="" for the csv module.')]),
('python_pathlib','https://docs.python.org/3.11/library/pathlib.html',[
('How do I test whether a path is a file?','Use Path.is_file() to check whether a path is a file.'),
('How do I read a text file with pathlib?','Use Path.read_text() with the required encoding.'),
('How do I create parent directories with pathlib?','Use Path.mkdir(parents=True, exist_ok=True).')]),
('python_subprocess','https://docs.python.org/3.11/library/subprocess.html',[
('How can I run an external command in Python?','Use subprocess.run() with a list of arguments.'),
('What does check=True do in subprocess.run?','It raises CalledProcessError when the command exits with a nonzero status.'),
('How can I limit how long a subprocess runs?','Pass a timeout in seconds to subprocess.run().')]),
('python_os','https://docs.python.org/3.11/library/os.html',[
('How do I read an environment variable?','Use os.getenv() to read an environment variable.'),
('How do I find the current working directory?','Use os.getcwd() to get the current working directory.'),
('How do I list entries in a directory?','Use os.listdir() to list directory entries.')]),
('python_socket','https://docs.python.org/3.11/library/socket.html',[
('What is SOCK_STREAM commonly used for?','SOCK_STREAM is commonly used for TCP connections.'),
('How do I limit blocking socket operations?','Use socket.settimeout() to set a timeout in seconds.'),
('Which method begins listening for socket connections?','Use listen() on a bound stream socket.')]),
('python_sqlite','https://docs.python.org/3.11/library/sqlite3.html',[
('How do I open a SQLite database in Python?','Use sqlite3.connect() to open a database connection.'),
('How should values be passed to a SQL query?','Use parameter placeholders and pass values separately.'),
('Which connection method saves a transaction?','Use commit() to commit the pending transaction.')]),
('python_venv','https://docs.python.org/3.11/library/venv.html',[
('How do I create a Python virtual environment?','Run python -m venv .venv to create a virtual environment.'),
('What is a virtual environment used for?','It isolates installed Python packages from other environments.'),
('Does a virtual environment include its own package directory?','Yes, it has its own directory for installed packages.')]),
('python_exceptions','https://docs.python.org/3.11/library/exceptions.html',[
('Which error indicates that a file does not exist?','FileNotFoundError indicates that a file or directory does not exist.'),
('What can cause a KeyError?','Looking up a missing key in a dictionary can raise KeyError.'),
('What does a TypeError usually indicate?','An operation received an object of an inappropriate type.')]),
('python_io','https://docs.python.org/3.11/library/io.html',[
('Does binary I/O read strings or bytes?','Binary I/O reads and writes bytes-like objects.'),
('Does text I/O encode and decode text?','Yes, text I/O handles encoding and decoding of strings.'),
('How can I specify a text file encoding?','Pass the encoding argument when opening a text file.')]),
('python_collections','https://docs.python.org/3.11/library/collections.html',[
('Which collection counts hashable objects?','collections.Counter counts hashable objects.'),
('Which collection supports efficient operations at both ends?','collections.deque supports efficient appends and pops at both ends.'),
('What does defaultdict provide?','It supplies a default value for a missing key through a factory.')]),
('python_argparse','https://docs.python.org/3.11/library/argparse.html',[
('Which module parses command-line arguments?','Use argparse to parse command-line arguments.'),
('How do I define an argument with argparse?','Call add_argument() on an ArgumentParser.'),
('Which method parses command-line arguments?','Call parse_args() to parse command-line arguments.')]),
('python_logging','https://docs.python.org/3.11/library/logging.html',[
('How do I get a named logger?','Call logging.getLogger() with the logger name.'),
('Which logging level is more severe: ERROR or DEBUG?','ERROR is more severe than DEBUG.'),
('Which method logs a warning?','Use logger.warning() to log a warning.')]),
('python_asyncio','https://docs.python.org/3.11/library/asyncio-task.html',[
('How do I run a coroutine as an asyncio task?','Use asyncio.create_task() to schedule a coroutine as a task.'),
('Does asyncio.sleep block the event loop?','No, awaiting asyncio.sleep() lets other tasks run.'),
('Which function runs an asyncio program?','asyncio.run() runs an asyncio program.')]),
('python_contextlib','https://docs.python.org/3.11/library/contextlib.html',[
('Which decorator helps create context managers?','Use contextlib.contextmanager to create a context manager from a generator.'),
('What does a context manager help manage?','It manages setup and cleanup around a with block.'),
('Which class manages multiple context managers?','contextlib.ExitStack manages multiple context managers.')]),
('sql_select','https://www.postgresql.org/docs/18/tutorial-select.html',[
('Which SQL command reads rows from a table?','Use SELECT to read rows from a table.'),
('Which SQL clause filters rows?','Use WHERE to filter rows.'),
('Which SQL clause sorts results?','Use ORDER BY to sort results.')]),
('sql_joins','https://www.postgresql.org/docs/18/tutorial-join.html',[
('What does a SQL join combine?','A join combines rows from multiple tables using a matching condition.'),
('What does an inner join return?','An inner join returns rows that satisfy the join condition.'),
('Does a left outer join keep unmatched left rows?','Yes, it keeps left rows and fills unmatched right columns with nulls.')]),
('sql_aggregate','https://www.postgresql.org/docs/18/tutorial-agg.html',[
('Which aggregate counts table rows?','COUNT(*) counts rows.'),
('Which SQL clause forms groups for aggregation?','Use GROUP BY to form groups for aggregation.'),
('Which clause filters groups after aggregation?','Use HAVING to filter groups after aggregation.')]),
('sql_transactions','https://www.postgresql.org/docs/18/tutorial-transactions.html',[
('Which SQL command finishes and saves a transaction?','COMMIT finishes and saves a transaction.'),
('Which SQL command cancels a transaction?','ROLLBACK cancels the changes in a transaction.'),
('Which SQL command starts a transaction block?','BEGIN starts a transaction block.')]),
]
