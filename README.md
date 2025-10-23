# Movie Recommendation System 

## Overview

This project preprocesses the **TMDB 5000 Movies** and **Credits** datasets to create a clean `tags` column combining **overview, genres, keywords, cast, and director**. The resulting dataset is ready for **NLP tasks** or **content-based movie recommendation systems**.

---

## Features Processed

* **Overview** → split into words
* **Genres & Keywords** → extracted and cleaned
* **Cast** → top 3 members
* **Crew** → director only

All features are combined into a single lowercase `tags` column.

---


## Dependencies

* Python 3.x
* Pandas
* Numpy
