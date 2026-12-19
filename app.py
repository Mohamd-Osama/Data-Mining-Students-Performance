import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.title("Data Preprocessing & Visualization ")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    # Reset session state if a new file is uploaded
    if "data" not in st.session_state or st.session_state.get("file_name") != uploaded_file.name:
        st.session_state.data = pd.read_csv(uploaded_file)
        st.session_state.file_name = uploaded_file.name

    data = st.session_state.data
    st.success("File successfully loaded!")
    st.write(f"Dataset Shape: {data.shape[0]} rows - {data.shape[1]} columns")

    tab1, tab2 = st.tabs(["Data Preprocessing", "Data Visualization"])

    # TAB 1: DATA PREPROCESSING
    
    with tab1:
        # 2. Data Preview
        st.subheader("Data Preview")

        if st.checkbox("Show Dataset Preview"):
            st.dataframe(data.head(10))

        if st.checkbox("Show Data Types & Summary"):
            summary_df = pd.DataFrame({
                "Data Type": data.dtypes.astype(str),
                "Missing Values": data.isna().sum(),
                "Unique Values": data.nunique(),
            })
            st.dataframe(summary_df)

        if st.checkbox("Show Unique Values of Categorical Features"):
            for column in data.select_dtypes(include="object").columns:
                st.write(f"{column} : {data[column].unique()}")
                st.write("-----")

        # 3. Clean Rows & Columns
        st.subheader("Clean Rows & Columns")

        dup_col = st.selectbox("Select column to check duplicates:", ["All Columns"] + list(data.columns))
        if dup_col == "All Columns":
            dup_count = int(data.duplicated().sum())
        else:
            dup_count = int(data[dup_col].duplicated().sum())

        st.write(f"Duplicate Rows: {dup_count}")
        if st.button("Drop Duplicate Rows"):
            if dup_col == "All Columns":
                data = data.drop_duplicates(keep="first").reset_index(drop=True)
            else:
                data = data.drop_duplicates(subset=[dup_col], keep="first").reset_index(drop=True)
            st.session_state.data = data
            st.success("Duplicate rows dropped!")
            st.dataframe(data.head(10))

        columns_to_drop = st.multiselect("Select columns to drop:", data.columns)
        if st.button("Drop Columns"):
            if columns_to_drop:
                data = data.drop(columns=columns_to_drop)
                st.session_state.data = data
                st.dataframe(data.head(10))
            else:
                st.warning("Please select at least one column to drop.")

        columns_to_check = st.multiselect("Select columns to check for NaN values:", data.columns)
        if columns_to_check:
            st.write(data[columns_to_check].isna().sum())
        if st.button("Drop Rows with NaN"):
            if columns_to_check:
                data = data.dropna(subset=columns_to_check).reset_index(drop=True)
                st.session_state.data = data
                st.dataframe(data.head(10))
            else:
                st.warning("Please select at least one column to check for NaN values.")

        
        # 4. Clean Column Values & Outliers (Column by Column)
        st.subheader("Clean Column Values & Outliers")

        clean_col = st.selectbox("Select Column to clean:", data.columns)
        st.write("Values Counts:", data[clean_col].value_counts())

        clean_strategy = st.selectbox(
            "Select Cleaning Operation:",
            (
                "Standardize Text (Strip & Title Case)",
                "Strip Prefix from Text",
                "Replace Specific Value",
                "Convert Column to Numeric",
                "Clip Numeric Values (Min / Max)",
                "Filter Rows by Numeric Range",
            ),
        )

        if clean_strategy == "Strip Prefix from Text":
            prefix_text = st.text_input("Prefix to remove:", value="")
            if st.button("Apply Prefix Removal"):
                data[clean_col] = (
                    data[clean_col].astype(str).str.replace(prefix_text, "", regex=False).str.strip()
                )
                st.session_state.data = data
                st.success(f"Removed '{prefix_text}' from '{clean_col}'.")

        elif clean_strategy == "Standardize Text (Strip & Title )":
            if st.button("Apply Text Standardization"):
                data[clean_col] = data[clean_col].apply(
                    lambda x: x.strip().title() if isinstance(x, str) else x
                )
                st.session_state.data = data
                st.success(f"Standardized text in '{clean_col}'.")

        elif clean_strategy == "Replace Specific Value":
            old_val = st.text_input("Value to replace:")
            replace_with_nan = st.checkbox("Replace with NaN")
            new_val = "" if replace_with_nan else st.text_input("New value:")
            if st.button("Apply Value Replacement"):
                target = np.nan if replace_with_nan else new_val
                data[clean_col] = data[clean_col].replace(old_val, target)
                st.session_state.data = data
                st.success(f"Replaced '{old_val}' in '{clean_col}'.")

        elif clean_strategy == "Convert Column to Numeric":
            if st.button("Convert to Numeric"):
                cleaned = (
                    data[clean_col]
                    .astype(str)
                    .str.replace(r"[^0-9.\-]", "", regex=True)
                    .replace("", np.nan)
                )
                data[clean_col] = pd.to_numeric(cleaned, errors="coerce")
                st.session_state.data = data
                st.success(f"Converted '{clean_col}' to numeric.")

        elif clean_strategy == "Clip Numeric Values (Min / Max)":
            min_clip = st.number_input("Minimum value:", value=0.0)
            max_clip = st.number_input("Maximum value:", value=100.0)
            if st.button("Apply Clip"):
                if pd.api.types.is_numeric_dtype(data[clean_col]):
                    data[clean_col] = data[clean_col].clip(lower=min_clip, upper=max_clip)
                    st.session_state.data = data
                    st.success(f"Clipped '{clean_col}' between {min_clip} and {max_clip}.")
                else:
                    st.warning("Selected column must be numeric.")

        elif clean_strategy == "Filter Rows by Numeric Range":
            min_valid = st.number_input("Keep rows >= :", value=10.0)
            max_valid = st.number_input("Keep rows <= :", value=80.0)
            if st.button("Filter Outlier Rows"):
                if pd.api.types.is_numeric_dtype(data[clean_col]):
                    mask = data[clean_col].isna() | (
                        (data[clean_col] >= min_valid) & (data[clean_col] <= max_valid)
                    )
                    data = data[mask].reset_index(drop=True)
                    st.session_state.data = data
                    st.success(f"Filtered '{clean_col}' to [{min_valid}, {max_valid}].")
                else:
                    st.warning("Selected column must be numeric.")

        # 5. Handle Missing Values
        st.subheader("Handle Missing Values")

        if st.checkbox("Show Missing Values"):
            st.write(data.isna().sum())

        col_option = st.selectbox("Select Column to treat missing values:", data.columns)
        st.write(data[col_option].value_counts())
        missing_values_clear = st.selectbox(
            "Select Missing Values Strategy:",
            (
                "Replace with Mean",
                "Replace with Median",
                "Replace with Mode",
                "Replace with 'Unknown'",
                "Replace with Custom Value",
            ),
        )

        replaced_value = None

        if missing_values_clear == "Replace with Mean":
            if pd.api.types.is_numeric_dtype(data[col_option]):
                replaced_value = round(float(data[col_option].mean()), 4)
                st.write("Mean value of column is :", replaced_value)
            else:
                st.warning("Mean requires a numeric column.")

        elif missing_values_clear == "Replace with Median":
            if pd.api.types.is_numeric_dtype(data[col_option]):
                replaced_value = float(data[col_option].median())
                st.write("Median value of column is :", replaced_value)
            else:
                st.warning("Median requires a numeric column.")

        elif missing_values_clear == "Replace with Mode":
            mode_vals = data[col_option].mode()
            if not mode_vals.empty:
                replaced_value = mode_vals[0]
                st.write("Mode value of column is :", replaced_value)

        elif missing_values_clear == "Replace with 'Unknown'":
            replaced_value = "Unknown"
            st.write("Replacement value is :", replaced_value)

        elif missing_values_clear == "Replace with Custom Value":
            custom_val = st.text_input("Enter custom value:")
            if pd.api.types.is_numeric_dtype(data[col_option]) and custom_val != "":
                try:
                    replaced_value = float(custom_val)
                except ValueError:
                    st.warning("Enter a valid number.")
            else:
                replaced_value = custom_val

        if st.button("Replace Null Values"):
            if replaced_value is not None:
                data[col_option] = data[col_option].fillna(replaced_value)
                st.session_state.data = data
                st.success(f"Null values in '{col_option}' replaced with {replaced_value}.")
            else:
                st.warning("Invalid replacement strategy for this column.")

        # 6. Handle Categorical Values
        st.subheader("Handle Categorical Values")

        cat_cols = data.select_dtypes(include="object").columns

        if len(cat_cols) > 0:
            cat_col = st.selectbox("Select categorical column:", cat_cols)
            unique_vals = list(data[cat_col].dropna().unique())
            st.write("Unique values:", unique_vals)

            encode_type = st.selectbox("Select Encoding Type:", ("One-Hot Encoding", "Ordinal Encoding"))

            if encode_type == "One-Hot Encoding":
                if st.button("Apply Encoding"):
                    data = pd.get_dummies(data, columns=[cat_col], dtype=int)
                    st.session_state.data = data
                    st.dataframe(data.head(10))

            elif encode_type == "Ordinal Encoding":
                order_text = st.text_input(
                    "Enter values in order (comma-separated):",
                    ", ".join(str(v) for v in unique_vals),
                )
                if st.button("Apply Encoding"):
                    ordered_vals = [x.strip() for x in order_text.split(",")]
                    mapping = {}
                    for i in range(len(ordered_vals)):
                        mapping[ordered_vals[i]] = i
                    data[cat_col] = data[cat_col].map(mapping)
                    st.session_state.data = data
                    st.dataframe(data.head(10))
        else:
            st.success("All categorical columns are encoded!")

        # 7. Final Output & Download
        st.subheader("Final Processed Data")
        st.write(f"Final Shape: {data.shape[0]} rows - {data.shape[1]} columns")
        st.dataframe(data.head(20))

        st.download_button(
            label="Download Processed CSV",
            data=data.to_csv(index=False).encode("utf-8"),
            file_name="processed_data.csv",
            mime="text/csv",
        )

    # TAB 2: Data Visualization
    with tab2:
        cleaned_file = st.file_uploader("Upload Cleaned CSV for Visualization (Optional):", type=["csv"])
        if cleaned_file is not None:
            viz_data = pd.read_csv(cleaned_file)
        else:
            viz_data = data

        # Simple Filter for Visualization
        filter_col = st.selectbox("Filter charts by column:", ["None"] + list(viz_data.columns))
        if filter_col != "None":
            selected_vals = st.multiselect(f"Select {filter_col} values:", viz_data[filter_col].dropna().unique())
            if selected_vals:
                viz_data = viz_data[viz_data[filter_col].isin(selected_vals)]

        if len(viz_data) > 0:
            # 1. Single Column Visualization
            st.subheader("Single Column Visualization")

            col = st.selectbox("Select column to visualize:", viz_data.columns)
            is_cat = viz_data[col].dtype == "object"

            if is_cat:
                chart_type = st.selectbox("Select Chart Type:", ("Bar Chart", "Pie Chart", "Donut Chart"))

                if chart_type == "Bar Chart":
                    counts = viz_data[col].value_counts()
                    fig = px.bar(x=counts.index, y=counts.values, title=f"Bar Chart of {col}")
                    st.plotly_chart(fig)

                elif chart_type == "Pie Chart":
                    fig = px.pie(viz_data, names=col, title=f"Pie Chart of {col}")
                    st.plotly_chart(fig)

                elif chart_type == "Donut Chart":
                    fig = px.pie(viz_data, names=col, hole=0.4, title=f"Donut Chart of {col}")
                    st.plotly_chart(fig)

            else:
                chart_type = st.selectbox("Select Chart Type:", ("Histogram", "Box Plot"))

                if chart_type == "Histogram":
                    fig = px.histogram(viz_data, x=col, nbins=25, title=f"Histogram of {col}")
                    st.plotly_chart(fig)

                elif chart_type == "Box Plot":
                    fig = px.box(viz_data, y=col, title=f"Box Plot of {col}")
                    st.plotly_chart(fig)

            # 2. Two Columns Comparison
            st.subheader("Compare Two Columns")

            x_col = st.selectbox("Select X-axis column:", viz_data.columns, key="viz_x")
            y_col = st.selectbox("Select Y-axis column:", viz_data.columns, key="viz_y")

            x_is_cat = viz_data[x_col].dtype == "object"
            y_is_num = pd.api.types.is_numeric_dtype(viz_data[y_col])

            if x_is_cat and y_is_num:
                comp_chart = st.selectbox("Select Comparison Chart:", ("Grouped Bar Chart (Average)", "Box Plot"))

                if comp_chart == "Grouped Bar Chart (Average)":
                    avg_df = viz_data.groupby(x_col, as_index=False)[y_col].mean()
                    fig = px.bar(avg_df, x=x_col, y=y_col, title=f"Average {y_col} by {x_col}")
                    st.plotly_chart(fig)

                elif comp_chart == "Box Plot":
                    fig = px.box(viz_data, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
                    st.plotly_chart(fig)

            elif pd.api.types.is_numeric_dtype(viz_data[x_col]) and y_is_num:
                comp_chart = st.selectbox("Select Comparison Chart:", ("Scatter Plot",))
                sample_df = viz_data.sample(min(2000, len(viz_data)), random_state=42)
                fig = px.scatter(sample_df, x=x_col, y=y_col, title=f"{x_col} vs {y_col}")
                st.plotly_chart(fig)

            else:
                st.info("Select a Categorical/Numeric X column with a Numeric Y column to compare.")

            # 3. Correlation Heatmap
            st.subheader("Correlation Heatmap")
            if st.checkbox("Show Correlation Heatmap"):
                num_cols = list(viz_data.select_dtypes(include="number").columns)
                selected_num = st.multiselect("Select numeric columns:", num_cols, default=num_cols[:8])
                if len(selected_num) >= 2:
                    corr_matrix = viz_data[selected_num].corr().round(2)
                    fig_heatmap = px.imshow(corr_matrix, text_auto=True, title="Correlation Matrix")
                    st.plotly_chart(fig_heatmap)
                else:
                    st.warning("Please select at least 2 numeric columns.")
        else:
            st.warning("No data available to plot with the current filter.")

else:
    st.info("Please upload a CSV file to begin processing.")