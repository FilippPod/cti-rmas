from datetime import datetime, timezone

import scrapy


class VendorReportsSpider(scrapy.Spider):
    name = "vendor_reports"

    allowed_domains = [
        "example-security-vendor.com",
    ]

    start_urls = [
        "https://example-security-vendor.com/threat-research/",
    ]

    custom_settings = {
        "FEEDS": {
            "../data/manifests/vendor_reports.jsonl": {
                "format": "jsonlines",
                "encoding": "utf8",
                "overwrite": True,
            }
        }
    }

    def parse(self, response):
        for article in response.css("article"):
            title = article.css("h1::text, h2::text, h3::text").get()
            url = article.css("a::attr(href)").get()

            if not title or not url:
                continue

            yield response.follow(
                url,
                callback=self.parse_report,
            )

        next_page = response.css(
            'a[rel="next"]::attr(href)'
        ).get()

        if next_page:
            yield response.follow(
                next_page,
                callback=self.parse,
            )

    def parse_report(self, response):
        title = response.css("h1::text").get()

        paragraphs = response.css(
            "article p::text, main p::text"
        ).getall()

        pdf_url = response.css(
            'a[href$=".pdf"]::attr(href)'
        ).get()

        text = "\n".join(
            paragraph.strip()
            for paragraph in paragraphs
            if paragraph.strip()
        )

        yield {
            "source": "example-security-vendor",
            "title": title.strip() if title else None,
            "url": response.url,
            "pdf_url": response.urljoin(pdf_url) if pdf_url else None,
            "text": text,
            "retrieved_at": datetime.now(
                timezone.utc
            ).isoformat(),
        }