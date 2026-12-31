from fetch_wb import *
run([(dt.date(2018,m,d),h) for m in range(1,13) for d in (1,15) for h in [18,24,42,48]],list(range(50)),12,'fields')
