SET GLOBAL long_query_time = 0.2;
SELECT @@long_query_time AS lqt, @@log_queries_not_using_indexes AS lqnui, @@slow_query_log AS enabled;
