document = """
Python is a popular programming language.
It is easy to learn and widely used.

Variables are used to store data.
Python supports integers, strings and floats.

Lists are ordered collections of elements.
Lists are mutable, meaning we can modify them.

Tuples are ordered collections too.
Unlike lists, tuples are immutable.

Functions are reusable blocks of code.
They help us organize our programs.
"""

doc_list = [chunk.strip() for chunk in document.split(".")]
new_doc_list = [doc_list[i]+". "+doc_list[i+1] for i in range(len(doc_list)-1) if i%2 == 0]
print(new_doc_list)


overlap_doc_list = [doc_list[i]+". "+doc_list[i+1] for i in range(len(doc_list)-1)]
print(overlap_doc_list)