// WeatherAnalysis.java - Hadoop MapReduce Weather Data Analysis

import java.io.IOException;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

public class p14 {

    // Mapper: emits (city, "temp,dew,wind")
    public static class WeatherMapper
            extends Mapper<Object, Text, Text, Text> {

        private Text outKey = new Text();
        private Text outVal = new Text();

        public void map(Object key, Text value, Context context)
                throws IOException, InterruptedException {

            // Expected: "YYYY-MM-DD City Temp Dew Wind"
            String[] parts = value.toString().trim().split("\\s+");

            if (parts.length >= 5) {
                try {
                    String city = parts[1];
                    double temp = Double.parseDouble(parts[2]);
                    double dew  = Double.parseDouble(parts[3]);
                    double wind = Double.parseDouble(parts[4]);

                    outKey.set(city);
                    outVal.set(temp + "," + dew + "," + wind);

                    context.write(outKey, outVal);
                } catch (NumberFormatException e) {
                    // Skip malformed numeric rows
                }
            }
        }
    }

    // Combiner/Reducer: sums and counts; emits partials or final averages
    public static class WeatherReducer
            extends Reducer<Text, Text, Text, Text> {

        private Text outVal = new Text();

        public void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {

            double totalTemp = 0, totalDew = 0, totalWind = 0;
            int count = 0;

            for (Text val : values) {
                String[] p = val.toString().split(",");
                if (p.length == 3) {
                    totalTemp += Double.parseDouble(p[0]);
                    totalDew  += Double.parseDouble(p[1]);
                    totalWind += Double.parseDouble(p[2]);
                    count++;
                }
            }

            if (count > 0) {
                double avgTemp = totalTemp / count;
                double avgDew  = totalDew / count;
                double avgWind = totalWind / count;

                String result = String.format(
                    "Avg Temp=%.2f C, Avg Dew=%.2f C, Avg Wind=%.2f km/h",
                    avgTemp, avgDew, avgWind
                );

                outVal.set(result);
                context.write(key, outVal);
            }
        }
    }

    // Driver
    public static void main(String[] args) throws Exception {

        if (args.length != 2) {
            System.err.println("Usage: WeatherAnalysis <input path> <output path>");
            System.exit(-1);
        }

        Configuration conf = new Configuration();
        Job job = Job.getInstance(conf, "weather analysis");

        job.setJarByClass(p14.class);
        job.setMapperClass(WeatherMapper.class);

        // Optional but useful since reduce is associative/commutative
        job.setCombinerClass(WeatherReducer.class);

        job.setReducerClass(WeatherReducer.class);

        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));

        System.exit(job.waitForCompletion(true) ? 0 : 1);
    }
}