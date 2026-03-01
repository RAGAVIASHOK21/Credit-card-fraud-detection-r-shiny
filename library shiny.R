library(shiny)
library(caret)
library(randomForest)
library(ggplot2)
library(dplyr)
library(readxl)
library(DT)
library(reshape2)

ui <- fluidPage(
  titlePanel("💳 Credit Card Fraud Detection Dashboard"),
  
  sidebarLayout(
    sidebarPanel(
      fileInput("file", "Upload CSV/XLSX Dataset", accept = c(".csv", ".xlsx")),
      actionButton("train", "Train Random Forest Model"),
      hr(),
      uiOutput("manual_input_ui"),
      actionButton("predict_btn", "Predict Fraud")
    ),
    
    mainPanel(
      verbatimTextOutput("dataset_info"),
      DTOutput("full_data"),
      verbatimTextOutput("model_info"),
      verbatimTextOutput("prediction_result"),
      
      h3("📈 Graphs"),
      plotOutput("plot_amount"),
      plotOutput("plot_class_count"),
      plotOutput("plot_corr")   
    )
  )
)


server <- function(input, output, session) {
  
  data <- reactiveVal(NULL)
  model <- reactiveVal(NULL)
  user_input <- reactiveVal(NULL)
  
  # Load dataset
  observeEvent(input$file, {
    req(input$file)
    file_path <- input$file$datapath
    ext <- tools::file_ext(file_path)
    
    if (ext == "csv") df <- read.csv(file_path)
    else if (ext == "xlsx") df <- read_excel(file_path)
    else {
      showNotification("Unsupported file type", type = "error")
      return(NULL)
    }
    
    data(df)
    
    output$full_data <- renderDT({
      datatable(df, 
                options = list(scrollX = TRUE, pageLength = 10),
                selection = "single")
    })
    
    output$dataset_info <- renderPrint({
      cat("✅ Dataset Loaded\n")
      cat("Rows:", nrow(df), "| Columns:", ncol(df), "\n")
    })
  })
  
  
  # Train model
  observeEvent(input$train, {
    req(data())
    df <- data()
    
    target_col <- names(df)[ncol(df)]
    df[[target_col]] <- as.factor(df[[target_col]])
    
    df <- df[, colSums(is.na(df)) < nrow(df)]
    
    drop_cols <- c("TransactionType","category","Category","type","Type",
                   "state","State","location","Location","city","City",
                   "country","Country","region","Region")
    df <- df[, !(names(df) %in% drop_cols), drop = FALSE]
    
    cat_cols <- names(df)[sapply(df, is.character)]
    for (col in cat_cols) {
      if (length(unique(df[[col]])) <= 50) df[[col]] <- as.factor(df[[col]])
      else df[[col]] <- NULL
    }
    
    set.seed(123)
    train_idx <- createDataPartition(df[[target_col]], p = 0.8, list = FALSE)
    train <- df[train_idx, ]
    test  <- df[-train_idx, ]
    
    valid_cols <- setdiff(names(train), target_col)
    model_formula <- as.formula(paste(target_col, "~", paste(valid_cols, collapse = " + ")))
    
    rf_model <- randomForest(model_formula, data = train, importance = TRUE)
    model(list(rf_model = rf_model, test = test, target = target_col, train = train))
    
    output$model_info <- renderPrint({
      pred <- predict(rf_model, test)
      cat("✅ Model trained successfully!\n")
      print(confusionMatrix(pred, test[[target_col]]))
    })
    
    num_cols <- names(df)[sapply(df, is.numeric)]
    num_cols <- setdiff(num_cols, target_col)
    
    output$manual_input_ui <- renderUI({
      lapply(num_cols, function(col) {
        numericInput(
          inputId = paste0("num_", col),
          label = col,
          value = NA
        )
      })
    })
  })
  
  
  # Autofill manual input fields
  observeEvent(input$full_data_rows_selected, {
    req(data())
    df <- data()
    
    selected_row <- input$full_data_rows_selected
    if (length(selected_row) == 0) return()
    
    row_data <- df[selected_row, ]
    
    num_cols <- names(df)[sapply(df, is.numeric)]
    target_col <- names(df)[ncol(df)]
    num_cols <- setdiff(num_cols, target_col)
    
    for (col in num_cols) {
      updateNumericInput(session,
                         inputId = paste0("num_", col),
                         value = row_data[[col]])
    }
    
    showNotification(
      paste("Auto-filled fields from row:", selected_row),
      type = "message",
      duration = 3
    )
  })
  
  
  # Predict
  observeEvent(input$predict_btn, {
    req(model())
    
    rf_model <- model()$rf_model
    num_cols <- names(model()$train)[sapply(model()$train, is.numeric)]
    num_cols <- setdiff(num_cols, model()$target)
    
    input_df <- as.data.frame(t(sapply(num_cols, function(col) {
      val <- input[[paste0("num_", col)]]
      if (is.na(val)) val <- mean(model()$train[[col]], na.rm = TRUE)
      return(val)
    })))
    
    colnames(input_df) <- num_cols
    user_input(input_df)
    
    pred <- predict(rf_model, input_df)
    
    output$prediction_result <- renderPrint({
      cat("🔍 FRAUD DETECTION RESULT\n")
      cat("Predicted Class:", as.character(pred), "\n")
    })
  })
  
  
  # 🚀 Graph 1 – Neon Histogram
  output$plot_amount <- renderPlot({
    req(data())
    df <- data()
    
    amount_col <- intersect(c("Amount","amount","TransactionAmt","amt"), names(df))
    target_col <- names(df)[ncol(df)]
    
    if (length(amount_col) > 0) {
      p <- ggplot(df, aes_string(x = amount_col[1], fill = "..x..")) +
        geom_histogram(bins = 25, alpha = 0.95) +
        scale_fill_gradientn(colours = c("#00f5d4","#00bbf9","#9b5de5","#f15bb5","#fee440")) +
        theme_minimal() +
        labs(title = "Transaction Amount Distribution (Neon Gradient)",
             x = "Transaction Amount", y = "Count", fill = "Amount")
      
      if (!is.null(user_input())) {
        user_amount <- user_input()[[amount_col[1]]]
        p <- p + 
          geom_vline(xintercept = user_amount, color = "black", size = 1.3, linetype = "dashed") +
          annotate("text", x = user_amount, y = 1,
                   label = paste("Your Input =", round(user_amount,2)),
                   color = "black", vjust = -0.5, size = 4)
      }
      print(p)
    }
  })
  
  
  # 🚀 Graph 2 – Fraud Class Count
  output$plot_class_count <- renderPlot({
    req(data())
    df <- data()
    target_col <- names(df)[ncol(df)]
    df[[target_col]] <- as.factor(df[[target_col]])
    
    ggplot(df, aes_string(x = target_col, fill = target_col)) +
      geom_bar(width = 0.6) +
      scale_fill_brewer(palette = "Set2") +
      theme_minimal() +
      labs(title = "Fraud Count by Class", x = "Class", y = "Count")
  })
  
  
  # 🚀 Graph 3 – Heatmap (Correlation Matrix)
  output$plot_corr <- renderPlot({
    req(data())
    df <- data()
    
    num_df <- df[, sapply(df, is.numeric), drop = FALSE]
    
    if (ncol(num_df) < 2) {
      plot.new()
      text(0.5, 0.5, "Not enough numeric columns for heatmap")
      return()
    }
    
    corr_matrix <- cor(num_df, use = "complete.obs")
    corr_melt <- melt(corr_matrix)
    
    ggplot(corr_melt, aes(Var1, Var2, fill = value)) +
      geom_tile(color = "white") +
      scale_fill_gradient2(low = "#d00000", high = "#0077b6",
                           mid = "white", midpoint = 0, limit = c(-1, 1)) +
      theme_minimal() +
      theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
      labs(title = "🔥 Correlation Heatmap", x = "", y = "", fill = "Correlation")
  })
  
}

shinyApp(ui, server)